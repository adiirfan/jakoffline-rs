//! JakOffline iOS app: UIKit + CAMetalLayer -> wgpu 30 (Metal) + holo-glass + CoreLocation offline GPS
//! + native inline UITextField chat composer with keyboard tracking & AMOLED/White theming.

#[cfg(not(target_os = "ios"))]
fn main() {
    eprintln!("jak-ios runs on iOS only (build with --target aarch64-apple-ios-sim or aarch64-apple-ios)");
}

#[cfg(target_os = "ios")]
fn main() {
    ios_app::main();
}

#[cfg(target_os = "ios")]
mod ios_app {
    use holo_glass_platform::gpu::Gl;
    use holo_glass_platform::render::{Renderer, RendererConfig};
    use jak_map::MapTheme;
    use jak_ui::JakApp;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use objc2::{ClassType, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{
        NSArray, NSBundle, NSNotification, NSNotificationCenter, NSObject, NSObjectProtocol,
        NSRunLoop, NSRunLoopCommonModes, NSSet, NSString, ns_string,
    };
    use objc2_quartz_core::{CADisplayLink, CAFrameRateRange, CAMetalLayer};
    use objc2_ui_kit::{
        UIApplication, UIApplicationDelegate, UIColor, UIEvent, UIGestureRecognizerState,
        UIPinchGestureRecognizer, UIResponder, UIScene, UISceneConnectionOptions, UISceneDelegate,
        UISceneSession, UIStatusBarStyle, UITextField, UITouch, UITraitCollection,
        UITraitEnvironment, UIView, UIViewAutoresizing, UIViewController, UIWindow, UIWindowScene,
        UIWindowSceneDelegate,
    };
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_int, c_void};
    use std::path::PathBuf;
    use std::ptr::NonNull;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::Mutex;

    #[link(name = "CoreLocation", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "AVFoundation", kind = "framework")]
    unsafe extern "C" {}

    unsafe extern "C" {
        fn _NSGetArgc() -> *mut c_int;
        fn _NSGetArgv() -> *mut *mut *mut c_char;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CLLocationCoordinate2D {
        latitude: f64,
        longitude: f64,
    }

    unsafe impl objc2::encode::Encode for CLLocationCoordinate2D {
        const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Struct(
            "CLLocationCoordinate2D",
            &[f64::ENCODING, f64::ENCODING],
        );
    }

    enum Ev {
        Touch { action: i32, x: f32, y: f32 },
        CancelDrag,
        Pinch { scale: f32, x: f32, y: f32 },
        Gps { lat: f64, lon: f64 },
        Heading(f32),
        Query(String),
        Keyboard(f64),
        Wake,
    }

    static QUEUE: Mutex<VecDeque<Ev>> = Mutex::new(VecDeque::new());
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static STATUS_STYLE: AtomicIsize = AtomicIsize::new(1); // LightContent for AMOLED Black

    fn post(ev: Ev) {
        if let Ok(mut q) = QUEUE.lock() {
            q.push_back(ev);
        }
    }

    fn drain() -> Vec<Ev> {
        QUEUE.lock().map(|mut q| q.drain(..).collect()).unwrap_or_default()
    }

    define_class!(
        #[unsafe(super = UIView)]
        #[thread_kind = MainThreadOnly]
        #[name = "JakMetalView"]
        struct JakMetalView;

        impl JakMetalView {
            #[unsafe(method(layerClass))]
            fn layer_class() -> &'static AnyClass {
                CAMetalLayer::class()
            }

            #[unsafe(method(touchesBegan:withEvent:))]
            fn touches_began(&self, touches: &NSSet<UITouch>, _e: Option<&UIEvent>) {
                // Tapping map or chat thread dismisses keyboard cleanly
                let _: Bool = unsafe { msg_send![self, endEditing: Bool::YES] };
                self.forward_touch(touches, 0);
            }

            #[unsafe(method(touchesMoved:withEvent:))]
            fn touches_moved(&self, touches: &NSSet<UITouch>, _e: Option<&UIEvent>) {
                self.forward_touch(touches, 1);
            }

            #[unsafe(method(touchesEnded:withEvent:))]
            fn touches_ended(&self, touches: &NSSet<UITouch>, _e: Option<&UIEvent>) {
                self.forward_touch(touches, 2);
            }

            #[unsafe(method(touchesCancelled:withEvent:))]
            fn touches_cancelled(&self, touches: &NSSet<UITouch>, _e: Option<&UIEvent>) {
                self.forward_touch(touches, 2);
            }

            #[unsafe(method(layoutSubviews))]
            fn layout_subviews(&self) {
                let _: () = unsafe { msg_send![super(self), layoutSubviews] };
                post(Ev::Wake);
            }

            #[unsafe(method(safeAreaInsetsDidChange))]
            fn safe_area_changed(&self) {
                let _: () = unsafe { msg_send![super(self), safeAreaInsetsDidChange] };
                post(Ev::Wake);
            }

            #[unsafe(method(traitCollectionDidChange:))]
            fn trait_changed(&self, previous: Option<&UITraitCollection>) {
                let _: () = unsafe { msg_send![super(self), traitCollectionDidChange: previous] };
                post(Ev::Wake);
            }
        }

        unsafe impl NSObjectProtocol for JakMetalView {}
    );

    impl JakMetalView {
        fn forward_touch(&self, touches: &NSSet<UITouch>, action: i32) {
            if touches.count() > 1 {
                post(Ev::CancelDrag);
                return;
            }
            if let Some(t) = touches.iter().next() {
                let p = t.locationInView(Some(self));
                let scale = self.contentScaleFactor().max(1.0);
                post(Ev::Touch {
                    action,
                    x: (p.x * scale) as f32,
                    y: (p.y * scale) as f32,
                });
            }
        }
    }

    define_class!(
        #[unsafe(super = UIViewController)]
        #[thread_kind = MainThreadOnly]
        #[name = "JakViewController"]
        struct JakViewController;

        impl JakViewController {
            #[unsafe(method(preferredStatusBarStyle))]
            fn status_style(&self) -> UIStatusBarStyle {
                UIStatusBarStyle(STATUS_STYLE.load(Ordering::Relaxed))
            }
        }

        unsafe impl NSObjectProtocol for JakViewController {}
    );

    define_class!(
        #[unsafe(super = NSObject)]
        #[thread_kind = MainThreadOnly]
        #[name = "JakTicker"]
        struct JakTicker;

        impl JakTicker {
            #[unsafe(method(tick:))]
            fn tick(&self, _link: &CADisplayLink) {
                tick_frame();
            }

            #[unsafe(method(pinched:))]
            fn pinched(&self, g: &UIPinchGestureRecognizer) {
                if g.state() == UIGestureRecognizerState::Changed {
                    let view = g.view();
                    let p = g.locationInView(view.as_deref());
                    let scale_px = view.as_deref().map(|v| v.contentScaleFactor().max(1.0)).unwrap_or(1.0);
                    post(Ev::Pinch {
                        scale: g.scale() as f32,
                        x: (p.x * scale_px) as f32,
                        y: (p.y * scale_px) as f32,
                    });
                    g.setScale(1.0);
                }
            }

            #[unsafe(method(sendTapped:))]
            fn send_tapped(&self, _sender: *mut AnyObject) {
                submit_inline_composer();
            }

            #[unsafe(method(textFieldShouldReturn:))]
            fn text_field_should_return(&self, _tf: *mut AnyObject) -> Bool {
                submit_inline_composer();
                Bool::YES
            }

            #[unsafe(method(keyboardChanged:))]
            fn keyboard_changed(&self, note: &NSNotification) {
                if let Some(info) = note.userInfo() {
                    let key = ns_string!("UIKeyboardFrameEndUserInfoKey");
                    let val: *mut AnyObject = unsafe { msg_send![&*info, objectForKey: key] };
                    if !val.is_null() {
                        let end_rect: CGRect = unsafe { msg_send![val, CGRectValue] };
                        let view_h = LIVE.with(|slot| {
                            slot.borrow()
                                .as_ref()
                                .map(|rc| rc.borrow().view.bounds().size.height)
                                .unwrap_or(0.0)
                        });
                        if view_h > 0.0 {
                            let kb_h = (view_h - end_rect.origin.y).max(0.0);
                            post(Ev::Keyboard(kb_h));
                        }
                    }
                }
            }

            #[unsafe(method(keyboardHidden:))]
            fn keyboard_hidden(&self, _note: &NSNotification) {
                post(Ev::Keyboard(0.0));
            }

            #[unsafe(method(appDidBecomeActive:))]
            fn app_did_become_active(&self, _note: &NSNotification) {
                LIVE.with(|slot| {
                    if let Some(rc) = slot.borrow().as_ref() {
                        let live = rc.borrow();
                        if let Some(mgr) = live.loc_mgr.as_ref() {
                            configure_core_location(mgr, live.last_nav_mode, true);
                        }
                    }
                });
                post(Ev::Wake);
            }

            #[unsafe(method(appDidEnterBackground:))]
            fn app_did_enter_background(&self, _note: &NSNotification) {
                LIVE.with(|slot| {
                    if let Some(rc) = slot.borrow().as_ref() {
                        let live = rc.borrow();
                        if !live.last_nav_mode {
                            if let Some(mgr) = live.loc_mgr.as_ref() {
                                unsafe {
                                    let _: () = msg_send![&**mgr, stopUpdatingLocation];
                                    let _: () = msg_send![&**mgr, stopUpdatingHeading];
                                }
                            }
                        }
                    }
                });
            }

            #[unsafe(method(locationManager:didUpdateLocations:))]
            fn did_update_locations(&self, _mgr: *mut AnyObject, locations: &NSArray<AnyObject>) {
                if let Some(loc) = locations.lastObject() {
                    let coord: CLLocationCoordinate2D = unsafe { msg_send![&*loc, coordinate] };
                    let acc: f64 = unsafe { msg_send![&*loc, horizontalAccuracy] };
                    if acc >= 0.0 {
                        post(Ev::Gps {
                            lat: coord.latitude,
                            lon: coord.longitude,
                        });
                    }
                }
            }

            #[unsafe(method(locationManager:didUpdateHeading:))]
            fn did_update_heading(&self, _mgr: *mut AnyObject, heading: *mut AnyObject) {
                if !heading.is_null() {
                    let true_h: f64 = unsafe { msg_send![heading, trueHeading] };
                    let mag_h: f64 = unsafe { msg_send![heading, magneticHeading] };
                    let h = if true_h >= 0.0 { true_h } else { mag_h };
                    if h >= 0.0 {
                        post(Ev::Heading(h as f32));
                    }
                }
            }

            #[unsafe(method(locationManager:didFailWithError:))]
            fn did_fail_with_error(&self, _mgr: *mut AnyObject, _err: *mut AnyObject) {}

            #[unsafe(method(locationManagerDidChangeAuthorization:))]
            fn did_change_auth(&self, mgr: *mut AnyObject) {
                if !mgr.is_null() {
                    let nav = LIVE.with(|slot| {
                        slot.borrow().as_ref().map(|rc| rc.borrow().last_nav_mode).unwrap_or(false)
                    });
                    unsafe {
                        let _: () = msg_send![mgr, setDesiredAccuracy: if nav { 10.0f64 } else { 100.0f64 }];
                        let _: () = msg_send![mgr, setDistanceFilter: if nav { 3.0f64 } else { 50.0f64 }];
                        let _: () = msg_send![mgr, setHeadingFilter: 3.0f64];
                        let _: () = msg_send![mgr, startUpdatingLocation];
                        if nav {
                            let _: () = msg_send![mgr, startUpdatingHeading];
                        } else {
                            let _: () = msg_send![mgr, stopUpdatingHeading];
                        }
                    }
                }
            }
        }

        unsafe impl NSObjectProtocol for JakTicker {}
    );

    define_class!(
        #[unsafe(super = UIResponder)]
        #[thread_kind = MainThreadOnly]
        #[name = "JakAppDelegate"]
        struct JakAppDelegate;

        unsafe impl NSObjectProtocol for JakAppDelegate {}

        unsafe impl UIApplicationDelegate for JakAppDelegate {
            #[unsafe(method(application:didFinishLaunchingWithOptions:))]
            fn did_finish_launching(
                &self,
                _app: &UIApplication,
                _options: *const AnyObject,
            ) -> bool {
                true
            }
        }
    );

    define_class!(
        #[unsafe(super = UIResponder)]
        #[thread_kind = MainThreadOnly]
        #[name = "JakSceneDelegate"]
        struct JakSceneDelegate;

        unsafe impl NSObjectProtocol for JakSceneDelegate {}

        unsafe impl UISceneDelegate for JakSceneDelegate {
            #[unsafe(method(scene:willConnectToSession:options:))]
            fn will_connect(
                &self,
                scene: &UIScene,
                _session: &UISceneSession,
                _options: &UISceneConnectionOptions,
            ) {
                let Some(scene) = scene.downcast_ref::<UIWindowScene>() else {
                    return;
                };
                connect_scene(self.mtm(), scene);
            }

            #[unsafe(method(sceneDidBecomeActive:))]
            fn did_become_active(&self, _scene: &UIScene) {
                ACTIVE.store(true, Ordering::Relaxed);
                post(Ev::Wake);
            }

            #[unsafe(method(sceneWillResignActive:))]
            fn will_resign_active(&self, _scene: &UIScene) {
                ACTIVE.store(false, Ordering::Relaxed);
            }
        }

        unsafe impl UIWindowSceneDelegate for JakSceneDelegate {}
    );

    struct ComposerUi {
        bar: Retained<UIView>,
        pill: Retained<UIView>,
        field: Retained<UITextField>,
        send_btn: Retained<UIView>,
    }

    struct Gfx {
        gl: Gl,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        renderer: Renderer,
        app: JakApp,
    }

    struct LiveUi {
        #[allow(dead_code)]
        mtm: MainThreadMarker,
        view: Retained<JakMetalView>,
        vc: Retained<JakViewController>,
        #[allow(dead_code)]
        window: Retained<UIWindow>,
        #[allow(dead_code)]
        ticker: Retained<JakTicker>,
        #[allow(dead_code)]
        link: Retained<CADisplayLink>,
        #[allow(dead_code)]
        loc_mgr: Option<Retained<AnyObject>>,
        speech_synth: Option<Retained<AnyObject>>,
        composer: ComposerUi,
        gfx: Option<Gfx>,
        frames_needed: u32,
        last_theme_dark: bool,
        last_nav_mode: bool,
        kb_height_pt: f64,
        last_layout_sig: (i32, i32, i32, i32),
    }

    thread_local! {
        static LIVE: RefCell<Option<Rc<RefCell<LiveUi>>>> = const { RefCell::new(None) };
    }

    fn rgba_color(r: f64, g: f64, b: f64, a: f64) -> Retained<UIColor> {
        UIColor::colorWithRed_green_blue_alpha(r, g, b, a)
    }

    fn build_inline_composer(mtm: MainThreadMarker, parent: &UIView, ticker: &JakTicker) -> ComposerUi {
        let zero = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(320.0, 54.0));
        let bar = UIView::initWithFrame(UIView::alloc(mtm), zero);
        let pill = UIView::initWithFrame(UIView::alloc(mtm), CGRect::new(CGPoint::new(14.0, 9.0), CGSize::new(292.0, 36.0)));
        pill.layer().setCornerRadius(18.0);
        pill.layer().setBorderWidth(1.0);

        let field = UITextField::initWithFrame(UITextField::alloc(mtm), CGRect::new(CGPoint::new(14.0, 0.0), CGSize::new(220.0, 36.0)));
        unsafe {
            let font_cls = AnyClass::get(c"UIFont").expect("UIFont");
            let font: *mut AnyObject = msg_send![font_cls, systemFontOfSize: 13.5f64];
            let _: () = msg_send![&*field, setFont: font];
            let _: () = msg_send![&*field, setReturnKeyType: 7isize]; // UIReturnKeySend
            let _: () = msg_send![&*field, setBorderStyle: 0isize];   // UITextBorderStyleNone
            let _: () = msg_send![&*field, setDelegate: ticker];
            let _: () = msg_send![&*field, setEnablesReturnKeyAutomatically: Bool::YES];
        }

        let send_btn: Retained<UIView> = unsafe {
            let btn_cls = AnyClass::get(c"UIButton").expect("UIButton");
            let raw: *mut UIView = msg_send![btn_cls, buttonWithType: 1isize]; // UIButtonTypeSystem
            let btn = Retained::retain(raw).expect("UIButton retain");
            let _: () = msg_send![&*btn, setTitle: ns_string!("Send"), forState: 0usize];
            let font_cls = AnyClass::get(c"UIFont").expect("UIFont");
            let bfont: *mut AnyObject = msg_send![font_cls, boldSystemFontOfSize: 12.5f64];
            let title_lbl: *mut AnyObject = msg_send![&*btn, titleLabel];
            if !title_lbl.is_null() {
                let _: () = msg_send![title_lbl, setFont: bfont];
            }
            btn.layer().setCornerRadius(14.0);
            btn.layer().setMasksToBounds(true);
            let _: () = msg_send![&*btn, addTarget: ticker, action: sel!(sendTapped:), forControlEvents: 1usize << 6];
            btn
        };

        pill.addSubview(&field);
        pill.addSubview(&send_btn);
        bar.addSubview(&pill);
        parent.addSubview(&bar);

        let comp = ComposerUi { bar, pill, field, send_btn };
        style_inline_composer(&comp, true);
        comp
    }

    fn style_inline_composer(comp: &ComposerUi, dark: bool) {
        let bar_bg = if dark { UIColor::blackColor() } else { UIColor::whiteColor() };
        let pill_bg = if dark {
            rgba_color(0x11 as f64 / 255.0, 0x11 as f64 / 255.0, 0x14 as f64 / 255.0, 1.0)
        } else {
            rgba_color(0xF4 as f64 / 255.0, 0xF5 as f64 / 255.0, 0xF7 as f64 / 255.0, 1.0)
        };
        let border_col = if dark {
            rgba_color(0x2A as f64 / 255.0, 0x2A as f64 / 255.0, 0x2E as f64 / 255.0, 1.0)
        } else {
            rgba_color(0xD8 as f64 / 255.0, 0xDB as f64 / 255.0, 0xE2 as f64 / 255.0, 1.0)
        };
        let txt_col = if dark { UIColor::whiteColor() } else { rgba_color(0.04, 0.04, 0.04, 1.0) };
        let ph_col = if dark {
            rgba_color(0x8A as f64 / 255.0, 0x8A as f64 / 255.0, 0x93 as f64 / 255.0, 1.0)
        } else {
            rgba_color(0x6E as f64 / 255.0, 0x73 as f64 / 255.0, 0x80 as f64 / 255.0, 1.0)
        };
        let btn_bg = if dark { UIColor::whiteColor() } else { rgba_color(0.04, 0.04, 0.04, 1.0) };
        let btn_fg = if dark { UIColor::blackColor() } else { UIColor::whiteColor() };

        comp.bar.setBackgroundColor(Some(&bar_bg));
        comp.pill.setBackgroundColor(Some(&pill_bg));
        comp.field.setTextColor(Some(&txt_col));
        unsafe { comp.field.setTintColor(Some(&txt_col)) };
        comp.send_btn.setBackgroundColor(Some(&btn_bg));

        unsafe {
            let cg_border: *mut AnyObject = msg_send![&*border_col, CGColor];
            let _: () = msg_send![&*comp.pill.layer(), setBorderColor: cg_border];
            let _: () = msg_send![&*comp.send_btn, setTitleColor: &*btn_fg, forState: 0usize];
            let _: () = msg_send![&*comp.field, setKeyboardAppearance: if dark { 2isize } else { 1isize }];
            // Styled attributed placeholder so it's readable in both AMOLED Black & Pure White
            if let (Some(attr_cls), Some(dict_cls)) = (
                AnyClass::get(c"NSAttributedString"),
                AnyClass::get(c"NSDictionary"),
            ) {
                let ph_str = ns_string!("Ask AI (e.g. dari Halte Layur ke PIK 2)...");
                let attrs: *mut AnyObject = msg_send![
                    dict_cls,
                    dictionaryWithObject: &*ph_col,
                    forKey: ns_string!("NSColor")
                ];
                let alloc: *mut AnyObject = msg_send![attr_cls, alloc];
                let attr_str: *mut AnyObject = msg_send![alloc, initWithString: ph_str, attributes: attrs];
                let _: () = msg_send![&*comp.field, setAttributedPlaceholder: attr_str];
                let _: () = msg_send![attr_str, release];
            }
        }
    }

    fn layout_inline_composer(comp: &ComposerUi, w: f64, h: f64, safe_bottom: f64, kb_h: f64) {
        let bar_h = 54.0;
        let bottom_off = safe_bottom.max(kb_h);
        let bar_y = (h - bar_h - bottom_off).max(0.0);
        let pad = 14.0;
        let pill_w = (w - pad * 2.0).max(80.0);
        let btn_w = 50.0;
        comp.bar.setFrame(CGRect::new(CGPoint::new(0.0, bar_y), CGSize::new(w, bar_h + bottom_off)));
        comp.pill.setFrame(CGRect::new(CGPoint::new(pad, 9.0), CGSize::new(pill_w, 36.0)));
        comp.field.setFrame(CGRect::new(CGPoint::new(14.0, 0.0), CGSize::new((pill_w - btn_w - 22.0).max(40.0), 36.0)));
        comp.send_btn.setFrame(CGRect::new(CGPoint::new(pill_w - btn_w - 4.0, 4.0), CGSize::new(btn_w, 28.0)));
    }

    fn submit_inline_composer() {
        let q = LIVE.with(|slot| {
            let b = slot.borrow();
            let live_rc = b.as_ref()?;
            let live = live_rc.borrow();
            let txt = live.composer.field.text()?.to_string();
            let trimmed = txt.trim().to_string();
            live.composer.field.setText(Some(ns_string!("")));
            let _: Bool = unsafe { msg_send![&*live.composer.field, resignFirstResponder] };
            if trimmed.is_empty() { None } else { Some(trimmed) }
        });
        if let Some(query) = q {
            post(Ev::Query(query));
        }
    }

    fn bundle_resource_dir() -> PathBuf {
        let bundle = NSBundle::mainBundle();
        if let Some(path) = bundle.resourcePath() {
            return PathBuf::from(path.to_string());
        }
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    }

    fn configure_core_location(mgr: &Retained<AnyObject>, high_power: bool, restart_fix: bool) {
        unsafe {
            // Adaptive battery mode:
            // - Navigation Mode: 10 m GPS accuracy, 3 m filter, compass heading ON (3 deg filter)
            // - Idle / Chat Mode: 100 m low-power GPS, 50 m filter, compass heading OFF!
            let _: () = msg_send![&**mgr, setDesiredAccuracy: if high_power { 10.0f64 } else { 100.0f64 }];
            let _: () = msg_send![&**mgr, setDistanceFilter: if high_power { 3.0f64 } else { 50.0f64 }];
            let _: () = msg_send![&**mgr, setHeadingFilter: 3.0f64];
            if restart_fix {
                let _: () = msg_send![&**mgr, stopUpdatingLocation];
            }
            let _: () = msg_send![&**mgr, startUpdatingLocation];
            if high_power {
                let _: () = msg_send![&**mgr, startUpdatingHeading];
            } else {
                let _: () = msg_send![&**mgr, stopUpdatingHeading];
            }
        }
    }

    fn start_core_location(ticker: &JakTicker) -> Option<Retained<AnyObject>> {
        let cls = AnyClass::get(c"CLLocationManager")?;
        let mgr: Retained<AnyObject> = unsafe {
            let alloc: *mut AnyObject = msg_send![cls, alloc];
            let obj: *mut AnyObject = msg_send![alloc, init];
            Retained::from_raw(obj)?
        };
        unsafe {
            let _: () = msg_send![&*mgr, setDelegate: ticker];
            let _: () = msg_send![&*mgr, requestWhenInUseAuthorization];
        }
        configure_core_location(&mgr, false, false);
        Some(mgr)
    }

    fn init_speech_synthesizer() -> Option<Retained<AnyObject>> {
        // Configure audio session for clear offline voice guidance (ducks background music)
        if let Some(sess_cls) = AnyClass::get(c"AVAudioSession") {
            unsafe {
                let sess: *mut AnyObject = msg_send![sess_cls, sharedInstance];
                if !sess.is_null() {
                    let mut err: *mut AnyObject = std::ptr::null_mut();
                    let cat = ns_string!("AVAudioSessionCategoryPlayback");
                    // AVAudioSessionCategoryOptionDuckOthers (0x2) | MixWithOthers (0x1)
                    let _: Bool = msg_send![sess, setCategory: cat, withOptions: 3usize, error: &mut err];
                    let _: Bool = msg_send![sess, setActive: Bool::YES, error: &mut err];
                }
            }
        }
        let cls = AnyClass::get(c"AVSpeechSynthesizer")?;
        unsafe {
            let alloc: *mut AnyObject = msg_send![cls, alloc];
            let obj: *mut AnyObject = msg_send![alloc, init];
            Retained::from_raw(obj)
        }
    }

    fn speak_ios(synth: Option<&Retained<AnyObject>>, text: &str, is_id: bool) {
        eprintln!("[JakOffline-iOS] Voice [{}]: {}", if is_id { "id-ID" } else { "en-US" }, text);
        let Some(synth) = synth else { return };
        let Some(utt_cls) = AnyClass::get(c"AVSpeechUtterance") else { return };
        let Some(voice_cls) = AnyClass::get(c"AVSpeechSynthesisVoice") else { return };
        unsafe {
            let ns_txt = NSString::from_str(text);
            let utt: *mut AnyObject = msg_send![utt_cls, speechUtteranceWithString: &*ns_txt];
            if utt.is_null() {
                return;
            }
            let lang = if is_id { ns_string!("id-ID") } else { ns_string!("en-US") };
            let voice: *mut AnyObject = msg_send![voice_cls, voiceWithLanguage: lang];
            if !voice.is_null() {
                let _: () = msg_send![utt, setVoice: voice];
            }
            let _: () = msg_send![utt, setRate: 0.52f32];
            // Interrupt previous stale announcement (AVSpeechBoundaryImmediate = 0)
            let _: Bool = msg_send![&**synth, stopSpeakingAtBoundary: 0isize];
            let _: () = msg_send![&**synth, speakUtterance: utt];
        }
    }

    fn init_gfx(layer: *mut c_void, w: u32, h: u32) -> Result<Gfx, String> {
        let res_dir = bundle_resource_dir();
        let fonts_dir = res_dir.join("fonts");
        if fonts_dir.is_dir() {
            unsafe { std::env::set_var("HOLO_FONT_DIR", &fonts_dir) };
        }

        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        desc.flags |= wgpu::InstanceFlags::DISCARD_HAL_LABELS;
        let instance = wgpu::Instance::new(desc);
        let surface = unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer))
        }
        .map_err(|e| format!("create_surface_unsafe: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("request_adapter: {e:?}"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("jakoffline-metal"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| format!("request_device: {e:?}"))?;

        let mut config = surface
            .get_default_config(&adapter, w.max(1), h.max(1))
            .ok_or_else(|| "surface.get_default_config returned None".to_string())?;
        let caps = surface.get_capabilities(&adapter);
        if let Some(&fmt) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = fmt;
        }
        surface.configure(&device, &config);

        let gl = Gl::new(device, queue, config.format);
        let max_tex = holo_glass_platform::gpu::max_texture_size(&gl).max(2048);
        let mut renderer = Renderer::new(
            &gl,
            RendererConfig {
                image_atlas: (1024.min(max_tex), 1024.min(max_tex)),
                image_atlas_max_h: 4096.min(max_tex),
                glyph_atlas: (2048.min(max_tex), 1024.min(max_tex)),
            },
        );
        renderer.load_fonts();

        let docs_dir = std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join("Documents"));
        let seed_db = res_dir.join("tj_offline.db");
        let db_path = if let Some(ref docs) = docs_dir {
            let _ = std::fs::create_dir_all(docs);
            let writable_db = docs.join("tj_offline.db");
            let needs_seed = std::fs::metadata(&writable_db).map(|m| m.len() < 1_000_000).unwrap_or(true);
            if needs_seed && seed_db.is_file() {
                let _ = std::fs::copy(&seed_db, &writable_db);
            }
            if writable_db.is_file() { writable_db } else { seed_db }
        } else {
            seed_db
        };
        let pm_path = res_dir.join("jakarta.pmtiles");
        // Enable optional iOS CoreML ANE OTA overlay (<Documents>/ai_ota) so lm_head/vocab_map updates
        // never require re-downloading frozen 243 MB embed_weight.q8 or reinstalling the IPA.
        if let Some(ref docs) = docs_dir {
            let ota_dir = docs.join("ai_ota");
            let _ = std::fs::create_dir_all(&ota_dir);
            unsafe {
                std::env::set_var("JAK_COREML_OTA_DIR", &ota_dir);
            }
        }
        // Prefer Apple Neural Engine (CoreML) bundle when present on physical iOS devices;
        // gracefully fall back to modular base GGUF or legacy merged GGUF otherwise.
        let ane_candidate = res_dir.join("qwen3_5_0_8b_ane");
        let base_gguf_candidate = res_dir.join("qwen35-0.8b-base-Q4_K_M.gguf");
        let gguf_candidate = res_dir.join("tj-qwen35-0.8b-Q4_K_M.gguf");
        let model_path = if ane_candidate.join("chunk_a.mlmodelc").exists() {
            Some(ane_candidate)
        } else if base_gguf_candidate.is_file() {
            Some(base_gguf_candidate)
        } else if gguf_candidate.is_file() {
            Some(gguf_candidate)
        } else {
            None
        };

        let mut initial_theme = MapTheme::AmoledBlack;
        let mut initial_query: Option<String> = None;
        let mut initial_gps: Option<(f64, f64)> = None;
        let mut initial_heading: Option<f32> = None;
        let mut initial_walk = false;
        let mut initial_north_up = false;
        for arg in std::env::args().skip(1) {
            if arg == "--theme=white" || arg == "--white" {
                initial_theme = MapTheme::PureWhite;
            } else if let Some(q) = arg.strip_prefix("--query=") {
                initial_query = Some(q.to_string());
            } else if let Some(g) = arg.strip_prefix("--gps=") {
                if let Some((a, b)) = g.split_once(',') {
                    if let (Ok(lat), Ok(lon)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
                        initial_gps = Some((lat, lon));
                    }
                }
            } else if let Some(h) = arg.strip_prefix("--heading=") {
                if let Ok(deg) = h.trim().parse::<f32>() {
                    initial_heading = Some(deg);
                }
            } else if arg == "--walk" || arg == "--guide" {
                initial_walk = true;
            } else if arg == "--north-up" {
                initial_north_up = true;
            }
        }

        let mut app = JakApp::new(&gl, db_path, pm_path, model_path, None, initial_theme)?;
        app.set_native_composer(true);
        if let Ok(home) = std::env::var("HOME") {
            app.set_storage_dir(PathBuf::from(home).join("Documents"));
        }
        if let Some((lat, lon)) = initial_gps {
            app.set_gps(lat, lon);
        }
        if let Some(deg) = initial_heading {
            app.set_heading(deg);
        }
        if initial_north_up {
            app.set_nav_heading_up(false);
        }
        if let Some(q) = initial_query {
            if initial_walk {
                app.run_query_sync(&q);
            } else {
                app.run_query(&q);
            }
        }
        if initial_walk {
            app.save_and_guide_current_route();
        }
        eprintln!(
            "[JakOffline-iOS] Initialized Metal surface {}x{} fmt={:?} res={}",
            w,
            h,
            config.format,
            res_dir.display()
        );
        Ok(Gfx {
            gl,
            surface,
            config,
            renderer,
            app,
        })
    }

    fn connect_scene(mtm: MainThreadMarker, scene: &UIWindowScene) {
        let window = UIWindow::initWithWindowScene(UIWindow::alloc(mtm), scene);
        let vc: Retained<JakViewController> =
            unsafe { msg_send![JakViewController::alloc(mtm), init] };
        let view: Retained<JakMetalView> =
            unsafe { msg_send![JakMetalView::alloc(mtm), initWithFrame: window.bounds()] };
        view.setAutoresizingMask(
            UIViewAutoresizing::FlexibleWidth | UIViewAutoresizing::FlexibleHeight,
        );
        view.setMultipleTouchEnabled(true);
        view.setBackgroundColor(Some(&UIColor::blackColor()));
        vc.setView(Some(&view));

        let ticker: Retained<JakTicker> =
            unsafe { msg_send![super(JakTicker::alloc(mtm).set_ivars(())), init] };
        let pinch = unsafe {
            UIPinchGestureRecognizer::initWithTarget_action(
                UIPinchGestureRecognizer::alloc(mtm),
                Some(&ticker),
                Some(sel!(pinched:)),
            )
        };
        view.addGestureRecognizer(&pinch);

        // Register for iOS software keyboard notifications
        let nc = NSNotificationCenter::defaultCenter();
        unsafe {
            let _: () = msg_send![
                &*nc,
                addObserver: &*ticker,
                selector: sel!(keyboardChanged:),
                name: ns_string!("UIKeyboardWillChangeFrameNotification"),
                object: std::ptr::null::<AnyObject>()
            ];
            let _: () = msg_send![
                &*nc,
                addObserver: &*ticker,
                selector: sel!(keyboardHidden:),
                name: ns_string!("UIKeyboardWillHideNotification"),
                object: std::ptr::null::<AnyObject>()
            ];
            let _: () = msg_send![
                &*nc,
                addObserver: &*ticker,
                selector: sel!(appDidBecomeActive:),
                name: ns_string!("UIApplicationDidBecomeActiveNotification"),
                object: std::ptr::null::<AnyObject>()
            ];
            let _: () = msg_send![
                &*nc,
                addObserver: &*ticker,
                selector: sel!(appDidEnterBackground:),
                name: ns_string!("UIApplicationDidEnterBackgroundNotification"),
                object: std::ptr::null::<AnyObject>()
            ];
        }

        let composer = build_inline_composer(mtm, &view, &ticker);
        let b = view.bounds();
        layout_inline_composer(&composer, b.size.width, b.size.height, 34.0, 0.0);

        window.setRootViewController(Some(&vc));
        window.makeKeyAndVisible();

        let loc_mgr = start_core_location(&ticker);
        let speech_synth = init_speech_synthesizer();

        let link = unsafe { CADisplayLink::displayLinkWithTarget_selector(&ticker, sel!(tick:)) };
        link.setPreferredFrameRateRange(CAFrameRateRange::new(30.0, 120.0, 120.0));
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };

        let live = Rc::new(RefCell::new(LiveUi {
            mtm,
            view,
            vc,
            window,
            ticker,
            link,
            loc_mgr,
            speech_synth,
            composer,
            gfx: None,
            frames_needed: 12,
            last_theme_dark: true,
            last_nav_mode: false,
            kb_height_pt: 0.0,
            last_layout_sig: (0, 0, 0, 0),
        }));
        LIVE.with(|slot| *slot.borrow_mut() = Some(live));
        ACTIVE.store(true, Ordering::Relaxed);
    }

    fn tick_frame() {
        let Some(live_rc) = LIVE.with(|slot| slot.borrow().clone()) else {
            return;
        };
        let mut live = live_rc.borrow_mut();
        if !ACTIVE.load(Ordering::Relaxed) {
            return;
        }

        let bounds = live.view.bounds();
        let insets = live.view.safeAreaInsets();
        let scale = unsafe { live.view.traitCollection().displayScale() }.max(1.0);
        if (live.view.contentScaleFactor() - scale).abs() > 0.01 {
            live.view.setContentScaleFactor(scale);
            live.view.layer().setContentsScale(scale);
        }
        let pw = (bounds.size.width * scale).round().max(1.0) as u32;
        let ph = (bounds.size.height * scale).round().max(1.0) as u32;

        if live.gfx.is_none() {
            let layer_ptr = Retained::as_ptr(&live.view.layer()) as *mut c_void;
            match init_gfx(layer_ptr, pw, ph) {
                Ok(g) => {
                    let is_dark = g.app.theme() == MapTheme::AmoledBlack;
                    live.last_theme_dark = is_dark;
                    style_inline_composer(&live.composer, is_dark);
                    STATUS_STYLE.store(if is_dark { 1 } else { 3 }, Ordering::Relaxed);
                    live.vc.setNeedsStatusBarAppearanceUpdate();
                    live.gfx = Some(g);
                    live.frames_needed = 12;
                }
                Err(e) => {
                    eprintln!("[JakOffline-iOS] init_gfx failed: {e}");
                    return;
                }
            }
        }

        let events = drain();
        if !events.is_empty() {
            live.frames_needed = live.frames_needed.max(6);
        }

        for ev in &events {
            if let Ev::Keyboard(kh) = *ev {
                live.kb_height_pt = kh;
            }
        }

        let layout_sig = (
            bounds.size.width.round() as i32,
            bounds.size.height.round() as i32,
            insets.bottom.round() as i32,
            live.kb_height_pt.round() as i32,
        );
        if layout_sig != live.last_layout_sig {
            live.last_layout_sig = layout_sig;
            layout_inline_composer(
                &live.composer,
                bounds.size.width,
                bounds.size.height,
                insets.bottom,
                live.kb_height_pt,
            );
            live.frames_needed = live.frames_needed.max(4);
        }

        let mut is_dark = live.last_theme_dark;
        let mut nav_mode = live.last_nav_mode;
        let kb_inset_px = (live.kb_height_pt * scale) as f32;
        let LiveUi { gfx: gfx_slot, frames_needed, speech_synth, .. } = &mut *live;
        if let Some(gfx) = gfx_slot.as_mut() {
            gfx.app.set_safe_insets((insets.top * scale) as f32, (insets.bottom * scale) as f32);
            gfx.app.set_keyboard_inset(kb_inset_px);

            for ev in events {
                match ev {
                    Ev::Touch { action, x, y } => {
                        let dirty = match action {
                            0 => gfx.app.on_pointer_down(x, y),
                            1 => gfx.app.on_pointer_move(x, y),
                            _ => {
                                gfx.app.on_pointer_up();
                                true
                            }
                        };
                        if dirty {
                            *frames_needed = (*frames_needed).max(6);
                        }
                    }
                    Ev::CancelDrag => {
                        gfx.app.cancel_drag();
                    }
                    Ev::Pinch { scale: s, x, y } => {
                        if gfx.app.on_pinch_at(s, x, y) {
                            *frames_needed = (*frames_needed).max(4);
                        }
                    }
                    Ev::Gps { lat, lon } => {
                        gfx.app.set_gps(lat, lon);
                        *frames_needed = (*frames_needed).max(4);
                    }
                    Ev::Heading(deg) => {
                        gfx.app.set_heading(deg);
                        if gfx.app.has_walk_nav() {
                            *frames_needed = (*frames_needed).max(2);
                        }
                    }
                    Ev::Query(q) => {
                        gfx.app.run_query(&q);
                        *frames_needed = (*frames_needed).max(8);
                    }
                    Ev::Keyboard(_) | Ev::Wake => {
                        *frames_needed = (*frames_needed).max(4);
                    }
                }
            }

            // Speak any queued offline turn-by-turn voice instructions via AVSpeechSynthesizer
            for (speech, is_id) in gfx.app.take_speech() {
                speak_ios(speech_synth.as_ref(), &speech, is_id);
            }

            if gfx.config.width != pw || gfx.config.height != ph {
                gfx.config.width = pw;
                gfx.config.height = ph;
                gfx.surface.configure(&gfx.gl.device, &gfx.config);
                *frames_needed = (*frames_needed).max(4);
            }

            is_dark = gfx.app.theme() == MapTheme::AmoledBlack;
            nav_mode = gfx.app.is_nav_mode();

            if gfx.app.poll_async(&gfx.gl) || gfx.app.needs_fast_redraw() {
                *frames_needed = (*frames_needed).max(2);
            }

            if *frames_needed > 0 {
                let frame = match gfx.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        gfx.surface.configure(&gfx.gl.device, &gfx.config);
                        return;
                    }
                    _ => return,
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                gfx.app.draw(&gfx.gl, &mut gfx.renderer, (pw, ph), scale as f32);
                gfx.gl.finish(&view, (pw, ph));
                gfx.gl.queue.present(frame);
                if gfx.renderer.wants_redraw() || gfx.app.needs_fast_redraw() {
                    *frames_needed = (*frames_needed).max(2);
                } else {
                    *frames_needed = (*frames_needed).saturating_sub(1);
                }
            }
        }

        if nav_mode != live.last_nav_mode {
            live.last_nav_mode = nav_mode;
            live.composer.bar.setHidden(nav_mode);
            if nav_mode {
                let _: Bool = unsafe { msg_send![&*live.composer.field, resignFirstResponder] };
            }
            if let Some(mgr) = live.loc_mgr.as_ref() {
                configure_core_location(mgr, nav_mode, false);
            }
        }

        if is_dark != live.last_theme_dark {
            live.last_theme_dark = is_dark;
            STATUS_STYLE.store(if is_dark { 1 } else { 3 }, Ordering::Relaxed);
            live.vc.setNeedsStatusBarAppearanceUpdate();
            let bg = if is_dark {
                UIColor::blackColor()
            } else {
                UIColor::whiteColor()
            };
            live.view.setBackgroundColor(Some(&bg));
            style_inline_composer(&live.composer, is_dark);
        }
    }

    pub fn main() {
        let _ = (
            JakSceneDelegate::class(),
            JakAppDelegate::class(),
            JakMetalView::class(),
            JakViewController::class(),
            JakTicker::class(),
        );
        let _mtm = MainThreadMarker::new().expect("main thread");
        let code = unsafe {
            #[allow(deprecated)]
            objc2_ui_kit::UIApplicationMain(
                *_NSGetArgc(),
                NonNull::new(*_NSGetArgv()).expect("argv"),
                None,
                Some(ns_string!("JakAppDelegate")),
            )
        };
        std::process::exit(code);
    }
}
