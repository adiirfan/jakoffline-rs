plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.jakoffline.app"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "dev.jakoffline.app"
        minSdk = 26
        targetSdk = 36
        versionCode = 16
        versionName = "0.3.11"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Sign with debug key so release APKs are directly sideloadable & upgrade cleanly over dev builds
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    androidResources {
        // Keep SQLite DB and PMTiles uncompressed so extraction & random access are instant
        noCompress += listOf("db", "pmtiles", "gguf")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
}
