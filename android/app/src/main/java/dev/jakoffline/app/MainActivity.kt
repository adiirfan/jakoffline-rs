package dev.jakoffline.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.text.InputType
import android.util.TypedValue
import android.view.Choreographer
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import java.io.File
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : Activity(), SurfaceHolder.Callback, LocationListener, SensorEventListener, Choreographer.FrameCallback {
    companion object {
        init {
            System.loadLibrary("jakoffline")
        }
        private const val REQ_LOC = 101
        private const val BASE_GGUF_NAME = "qwen35-0.8b-base-Q4_K_M.gguf"
        private const val LEGACY_GGUF_NAME = "tj-qwen35-0.8b-Q4_K_M.gguf"
    }

    private external fun nativeInit(dataDir: String, modelPath: String, density: Float, safeTop: Float, safeBottom: Float)
    private external fun nativeSetModelDir(modelDir: String)
    private external fun nativeSurfaceCreated(surface: Surface)
    private external fun nativeSurfaceChanged(w: Int, h: Int)
    private external fun nativeSurfaceDestroyed()
    private external fun nativeDraw(): Boolean
    private external fun nativePollAi(): Int
    private external fun nativeTouch(action: Int, x: Float, y: Float): Boolean
    private external fun nativeCancelDrag()
    private external fun nativePinch(scaleFactor: Float, fx: Float, fy: Float)
    private external fun nativeSetGps(lat: Double, lon: Double)
    private external fun nativeSetHeading(headingDeg: Float): Boolean
    private external fun nativeTakeSpeech(): String
    private external fun nativeSetKeyboardInset(insetPx: Float)
    private external fun nativeIsDarkTheme(): Boolean
    private external fun nativeIsNavMode(): Boolean
    private external fun nativeRunQuery(query: String)

    private lateinit var rootLayout: FrameLayout
    private lateinit var surfaceView: SurfaceView
    private lateinit var composerBar: LinearLayout
    private lateinit var inputPill: LinearLayout
    private lateinit var editText: EditText
    private lateinit var sendButton: TextView
    private lateinit var scaleDetector: ScaleGestureDetector

    private var surfaceReady = false
    private var framePending = false
    private var aiPollScheduled = false
    private var pendingIntentQuery: String? = null
    private var lastDarkTheme = true
    private var lastNavMode = false
    private var gpsHighPower = false
    private var gpsActive = false
    private var compassRegistered = false
    private var lastKbInset = 0
    private var baseSafeBottomPx = 0
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var sensorManager: SensorManager? = null
    private val rotMatrix = FloatArray(9)
    private val orientAngles = FloatArray(3)
    private var lastHeadingSent = -999f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        window.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.BLACK
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility = (
            View.SYSTEM_UI_FLAG_LAYOUT_STABLE or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
        )

        extractOfflineAssets()
        val modelPath = findModelPath()
        val density = resources.displayMetrics.density
        val resId = resources.getIdentifier("status_bar_height", "dimen", "android")
        val statusBarPx = if (resId > 0) resources.getDimensionPixelSize(resId).toFloat() else 28f * density
        val navId = resources.getIdentifier("navigation_bar_height", "dimen", "android")
        baseSafeBottomPx = if (navId > 0) resources.getDimensionPixelSize(navId).coerceAtMost((24f * density).roundToInt()) else (12f * density).roundToInt()

        nativeInit(filesDir.absolutePath, modelPath, density, statusBarPx, baseSafeBottomPx.toFloat())
        val modelDir = (getExternalFilesDir(null) ?: filesDir).absolutePath
        nativeSetModelDir(modelDir)
        pendingIntentQuery = intent?.getStringExtra("query")?.takeIf { it.isNotBlank() }

        scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                nativeCancelDrag()
                return true
            }

            override fun onScale(detector: ScaleGestureDetector): Boolean {
                nativePinch(detector.scaleFactor, detector.focusX, detector.focusY)
                requestDraw()
                return true
            }
        })

        surfaceView = object : SurfaceView(this) {
            override fun onTouchEvent(event: MotionEvent): Boolean {
                if (event.actionMasked == MotionEvent.ACTION_DOWN && editText.hasFocus()) {
                    dismissKeyboard()
                }
                scaleDetector.onTouchEvent(event)
                if (event.pointerCount > 1 || scaleDetector.isInProgress) {
                    if (event.actionMasked == MotionEvent.ACTION_POINTER_DOWN) {
                        nativeCancelDrag()
                    }
                    return true
                }
                val act = when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> 0
                    MotionEvent.ACTION_MOVE -> 1
                    else -> 2
                }
                nativeTouch(act, event.x, event.y)
                syncComposerTheme()
                drainSpeech()
                requestDraw()
                ensureAiPoll()
                return true
            }
        }
        surfaceView.holder.addCallback(this)

        rootLayout = FrameLayout(this)
        rootLayout.addView(
            surfaceView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            ),
        )

        buildInlineComposer(density)
        setContentView(rootLayout)
        setupKeyboardInsets(density)
        initOfflineTts()
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        startOfflineGps()
    }

    private fun initOfflineTts() {
        try {
            tts = TextToSpeech(this) { status ->
                if (status == TextToSpeech.SUCCESS) {
                    ttsReady = true
                    val idLoc = Locale("id", "ID")
                    val res = tts?.isLanguageAvailable(idLoc) ?: TextToSpeech.LANG_NOT_SUPPORTED
                    tts?.language = if (res >= TextToSpeech.LANG_AVAILABLE) idLoc else Locale.US
                    tts?.setSpeechRate(1.02f)
                    android.util.Log.i("JakOffline", "Offline TTS ready (id-ID avail=$res)")
                    rootLayout.post { drainSpeech() }
                } else {
                    android.util.Log.w("JakOffline", "Offline TTS init status=$status")
                }
            }
        } catch (e: Exception) {
            android.util.Log.w("JakOffline", "Offline TTS init failed: ${e.message}")
        }
    }

    private fun drainSpeech() {
        val raw = try {
            nativeTakeSpeech()
        } catch (_: Exception) {
            ""
        }
        if (raw.isEmpty()) return
        val engine = tts
        for (line in raw.split('\n')) {
            val idx = line.indexOf('|')
            if (idx <= 0) continue
            val lang = line.substring(0, idx)
            val text = line.substring(idx + 1).trim()
            if (text.isEmpty()) continue
            android.util.Log.i("JakOffline", "Voice [$lang]: $text")
            if (ttsReady && engine != null) {
                val loc = if (lang == "id") Locale("id", "ID") else Locale.US
                if (engine.isLanguageAvailable(loc) >= TextToSpeech.LANG_AVAILABLE) {
                    engine.language = loc
                }
                engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "jak_nav_${System.currentTimeMillis()}")
            }
        }
    }

    override fun onResume() {
        super.onResume()
        val nav = try { nativeIsNavMode() } catch (_: Exception) { false }
        lastNavMode = nav
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
            || checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        ) {
            startOfflineGps(highPower = nav)
        }
        updateCompassSubscription(enable = nav)
    }

    override fun onPause() {
        super.onPause()
        updateCompassSubscription(enable = false)
        // Stop GPS radio completely in background unless active turn-by-turn navigation is running
        if (!lastNavMode) {
            stopOfflineGps()
        }
    }

    private fun updateCompassSubscription(enable: Boolean) {
        if (enable == compassRegistered) return
        val sm = sensorManager ?: return
        if (enable) {
            val rot = sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            if (rot != null) {
                sm.registerListener(this, rot, SensorManager.SENSOR_DELAY_UI)
                compassRegistered = true
            }
        } else {
            sm.unregisterListener(this)
            compassRegistered = false
        }
    }

    private fun stopOfflineGps() {
        if (!gpsActive) return
        val lm = getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: return
        try {
            lm.removeUpdates(this)
        } catch (_: Exception) {
        }
        gpsActive = false
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        tts = null
        super.onDestroy()
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)
            SensorManager.getOrientation(rotMatrix, orientAngles)
            var deg = Math.toDegrees(orientAngles[0].toDouble()).toFloat()
            if (deg < 0f) deg += 360f
            val delta = kotlin.math.abs(((deg - lastHeadingSent + 540f) % 360f) - 180f)
            if (delta >= 2f || lastHeadingSent < -100f) {
                lastHeadingSent = deg
                if (nativeSetHeading(deg)) {
                    requestDraw()
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    private fun dp(density: Float, value: Float): Int = (value * density).roundToInt()

    private fun buildInlineComposer(density: Float) {
        composerBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(density, 14f), dp(density, 9f), dp(density, 14f), dp(density, 9f))
        }

        inputPill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(density, 14f), dp(density, 4f), dp(density, 4f), dp(density, 4f))
        }

        editText = EditText(this).apply {
            hint = "Ask AI (e.g. dari Halte Layur ke PIK 2)..."
            setSingleLine(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            background = null
            setPadding(0, dp(density, 4f), dp(density, 8f), dp(density, 4f))
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_ACTION_SEND
            setOnEditorActionListener { _, actionId, event ->
                val isEnter = event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN
                if (actionId == EditorInfo.IME_ACTION_SEND || actionId == EditorInfo.IME_ACTION_DONE || isEnter) {
                    submitComposerText()
                    true
                } else {
                    false
                }
            }
        }

        sendButton = TextView(this).apply {
            text = "Send"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(dp(density, 13f), 0, dp(density, 13f), 0)
            setOnClickListener { submitComposerText() }
        }

        inputPill.addView(
            editText,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f),
        )
        inputPill.addView(
            sendButton,
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(density, 28f)),
        )

        composerBar.addView(
            inputPill,
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(density, 36f)),
        )

        val lp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            dp(density, 54f),
            Gravity.BOTTOM,
        )
        lp.bottomMargin = baseSafeBottomPx
        rootLayout.addView(composerBar, lp)
        applyComposerTheme(true)
    }

    private fun setupKeyboardInsets(density: Float) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            rootLayout.setOnApplyWindowInsetsListener { _, insets ->
                val imeBottom = insets.getInsets(WindowInsets.Type.ime()).bottom
                val navBottom = insets.getInsets(WindowInsets.Type.navigationBars()).bottom
                if (navBottom > 0) {
                    baseSafeBottomPx = navBottom
                }
                applyKeyboardInset(imeBottom)
                insets
            }
        } else {
            val threshold = dp(density, 120f)
            rootLayout.viewTreeObserver.addOnGlobalLayoutListener {
                val r = Rect()
                rootLayout.getWindowVisibleDisplayFrame(r)
                val diff = rootLayout.rootView.height - r.bottom
                val kb = if (diff > threshold) diff else 0
                applyKeyboardInset(kb)
            }
        }
    }

    private fun applyKeyboardInset(kbPx: Int) {
        if (kbPx == lastKbInset) return
        lastKbInset = kbPx
        val lp = composerBar.layoutParams as FrameLayout.LayoutParams
        lp.bottomMargin = max(baseSafeBottomPx, kbPx)
        composerBar.layoutParams = lp
        nativeSetKeyboardInset(kbPx.toFloat())
        requestDraw()
    }

    private fun submitComposerText() {
        val q = editText.text.toString().trim()
        if (q.isEmpty()) return
        editText.setText("")
        dismissKeyboard()
        nativeRunQuery(q)
        requestDraw()
    }

    private fun dismissKeyboard() {
        editText.clearFocus()
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        imm?.hideSoftInputFromWindow(editText.windowToken, 0)
    }

    private fun syncComposerTheme() {
        val dark = nativeIsDarkTheme()
        if (dark != lastDarkTheme) {
            lastDarkTheme = dark
            applyComposerTheme(dark)
        }
        val nav = nativeIsNavMode()
        if (nav != lastNavMode) {
            lastNavMode = nav
            composerBar.visibility = if (nav) View.GONE else View.VISIBLE
            if (nav) {
                dismissKeyboard()
            }
            // Adaptive battery saver: high-accuracy GPS + compass ONLY during Navigation Mode!
            updateCompassSubscription(enable = nav)
            if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                || checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
            ) {
                startOfflineGps(highPower = nav)
            }
        }
    }

    private fun applyComposerTheme(dark: Boolean) {
        val density = resources.displayMetrics.density
        composerBar.setBackgroundColor(if (dark) Color.BLACK else Color.WHITE)
        val pillBg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 18f * density
            setColor(if (dark) Color.parseColor("#111114") else Color.parseColor("#F4F5F7"))
            setStroke(dp(density, 1f).coerceAtLeast(1), if (dark) Color.parseColor("#2A2A2E") else Color.parseColor("#D8DBE2"))
        }
        inputPill.background = pillBg
        editText.setTextColor(if (dark) Color.WHITE else Color.parseColor("#0A0A0A"))
        editText.setHintTextColor(if (dark) Color.parseColor("#8A8A93") else Color.parseColor("#6E7380"))

        val sendBg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 14f * density
            setColor(if (dark) Color.WHITE else Color.parseColor("#0A0A0A"))
        }
        sendButton.background = sendBg
        sendButton.setTextColor(if (dark) Color.BLACK else Color.WHITE)

        @Suppress("DEPRECATION")
        window.navigationBarColor = if (dark) Color.BLACK else Color.WHITE
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val mask = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.insetsController?.setSystemBarsAppearance(if (dark) 0 else mask, mask)
        } else {
            @Suppress("DEPRECATION")
            var flags = View.SYSTEM_UI_FLAG_LAYOUT_STABLE or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
            if (!dark) {
                @Suppress("DEPRECATION")
                flags = flags or View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    @Suppress("DEPRECATION")
                    flags = flags or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
                }
            }
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = flags
        }
    }

    private fun findModelPath(): String {
        val dirs = listOfNotNull(getExternalFilesDir(null), filesDir)
        // Prefer modular frozen base GGUF (paired with incremental jak_lora.gguf + jak_medusa_v4.bin)
        for (d in dirs) {
            val base = File(d, BASE_GGUF_NAME)
            if (base.isFile && base.length() > 100_000_000L) {
                return base.absolutePath
            }
        }
        // Fallback to legacy merged GGUF for existing installs
        for (d in dirs) {
            val legacy = File(d, LEGACY_GGUF_NAME)
            if (legacy.isFile && legacy.length() > 10_000_000L) {
                return legacy.absolutePath
            }
        }
        return ""
    }

    private fun extractOfflineAssets() {
        val pkgUpdated = try {
            packageManager.getPackageInfo(packageName, 0).lastUpdateTime
        } catch (_: Exception) {
            0L
        }
        val hasOtaDb = File(filesDir, "db_update_prefs.json").exists()
        for (name in listOf("tj_offline.db", "jakarta.pmtiles", "jak_medusa_v4.bin")) {
            val out = File(filesDir, name)
            val forceRefresh = (name == "tj_offline.db" && out.exists() && out.lastModified() < pkgUpdated && (!hasOtaDb || out.length() < 16_000_000L))
                || (name == "jak_medusa_v4.bin" && out.exists() && out.lastModified() < pkgUpdated)
            if (out.exists() && out.length() > 1024 && !forceRefresh) continue
            try {
                assets.open(name).use { inp ->
                    out.outputStream().use { dst -> inp.copyTo(dst) }
                }
            } catch (_: Exception) {
            }
        }
        getExternalFilesDir(null)?.let { extDir ->
            val src = File(filesDir, "jak_medusa_v4.bin")
            val dst = File(extDir, "jak_medusa_v4.bin")
            if (src.isFile && (!dst.isFile || dst.length() != src.length() || dst.lastModified() < src.lastModified())) {
                try { src.copyTo(dst, overwrite = true) } catch (_: Exception) {}
            }
        }
    }

    private fun startOfflineGps(highPower: Boolean = false) {
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED
            && checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(
                arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION),
                REQ_LOC,
            )
            return
        }
        val lm = getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: return
        try {
            if (gpsActive && gpsHighPower == highPower) {
                // Already subscribed at the requested power tier; just check for a fresher cached fix
                val providers = mutableListOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) providers.add(0, LocationManager.FUSED_PROVIDER)
                var best: Location? = null
                for (p in providers) {
                    val loc = try { lm.getLastKnownLocation(p) } catch (_: Exception) { null }
                    if (loc != null && (best == null || loc.time > best.time)) best = loc
                }
                if (best != null) {
                    nativeSetGps(best.latitude, best.longitude)
                    requestDraw()
                }
                return
            }
            if (gpsActive) {
                try { lm.removeUpdates(this) } catch (_: Exception) {}
                gpsActive = false
            }
            val providers = mutableListOf(
                LocationManager.GPS_PROVIDER,
                LocationManager.NETWORK_PROVIDER,
                LocationManager.PASSIVE_PROVIDER,
            )
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                providers.add(0, LocationManager.FUSED_PROVIDER)
            }
            var best: Location? = null
            for (p in providers) {
                val loc = try {
                    lm.getLastKnownLocation(p)
                } catch (_: Exception) {
                    null
                }
                if (loc != null && (best == null || loc.time > best.time)) {
                    best = loc
                }
            }
            if (best != null) {
                nativeSetGps(best.latitude, best.longitude)
                requestDraw()
            }
            // Adaptive battery intervals:
            // - Navigation mode: 2.5s / 5m for smooth turn-by-turn tracking
            // - Idle / Chat mode: 30s / 50m so GPS stays fresh when moving without draining battery
            val minTimeMs = if (highPower) 2500L else 30_000L
            val minDistM = if (highPower) 5f else 50f
            for (p in providers) {
                if (p == LocationManager.PASSIVE_PROVIDER) continue
                try {
                    if (lm.isProviderEnabled(p)) {
                        lm.requestLocationUpdates(p, minTimeMs, minDistM, this)
                    }
                } catch (_: Exception) {
                }
            }
            gpsHighPower = highPower
            gpsActive = true
        } catch (_: SecurityException) {
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_LOC && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startOfflineGps(highPower = lastNavMode)
        }
    }

    override fun onLocationChanged(location: Location) {
        nativeSetGps(location.latitude, location.longitude)
        drainSpeech()
        requestDraw()
    }

    private val aiPollRunnable = object : Runnable {
        override fun run() {
            aiPollScheduled = false
            if (!surfaceReady) return
            when (nativePollAi()) {
                2 -> {
                    requestDraw()
                    ensureAiPoll()
                }
                1 -> ensureAiPoll()
            }
        }
    }

    private fun ensureAiPoll() {
        if (!surfaceReady || aiPollScheduled) return
        aiPollScheduled = true
        surfaceView.postDelayed(aiPollRunnable, 120L)
    }

    private fun requestDraw() {
        if (!surfaceReady || framePending) return
        framePending = true
        Choreographer.getInstance().postFrameCallback(this)
    }

    override fun doFrame(frameTimeNanos: Long) {
        framePending = false
        if (!surfaceReady) return
        val more = nativeDraw()
        syncComposerTheme()
        if (more) {
            requestDraw()
        }
        ensureAiPoll()
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceReady = true
        nativeSurfaceCreated(holder.surface)
        pendingIntentQuery?.let { q ->
            pendingIntentQuery = null
            nativeRunQuery(q)
        }
        requestDraw()
        ensureAiPoll()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        surfaceReady = true
        nativeSurfaceChanged(width, height)
        requestDraw()
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        if (framePending) {
            Choreographer.getInstance().removeFrameCallback(this)
            framePending = false
        }
        if (aiPollScheduled) {
            surfaceView.removeCallbacks(aiPollRunnable)
            aiPollScheduled = false
        }
        nativeSurfaceDestroyed()
    }
}
