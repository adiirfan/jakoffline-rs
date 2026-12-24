//! Persistent Saved Trip Guidance + offline voice navigation state machine.
//!
//! Turning any single or multi-stop route into a saved trip persists it to
//! `<storage_dir>/saved_trip.json` so it survives closing & reopening the app,
//! provides step-by-step live GPS + street-level voice guidance (walking via
//! PMTiles A* router + transit leg stop-approach alerts), and can be deleted
//! cleanly with one tap (`Done`) when the journey is finished.

use jak_map::pmtiles::PmTilesArchive;
use jak_map::walk::{compute_walk_route, WalkNavigator};
use jak_router::{haversine_m, RouteOption, RouteResponse};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum GuidanceStep {
    WalkToStop {
        title: String,
        target_name: String,
        target_coord: [f64; 2],
        est_walk_m: i32,
        note: String,
    },
    RideTransit {
        route: String,
        category: String,
        headsign: String,
        board_stop: String,
        alight_stop: String,
        alight_coord: [f64; 2],
        num_stops: usize,
        est_ride_min: i32,
    },
    TransferStep {
        stop_name: String,
        to_stop: String,
        coord: [f64; 2],
        note: String,
        is_waypoint: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedTripState {
    pub route: RouteResponse,
    pub selected_opt: usize,
    pub current_step: usize,
    pub muted: bool,
    pub lang_id: bool,
}

#[derive(Clone, Debug)]
pub struct GuidanceBanner {
    pub arrow: &'static str,
    pub headline: String,
    pub instruction: String,
    pub sub: String,
    pub eta_label: String,
    pub target_name: String,
    pub muted: bool,
    pub step_idx: usize,
    pub step_count: usize,
    pub is_walk: bool,
}

pub struct SavedTripGuidance {
    pub state: SavedTripState,
    pub steps: Vec<GuidanceStep>,
    pub walk_nav: Option<WalkNavigator>,
    approaching_spoken: bool,
    arrived_spoken: bool,
}

pub fn build_guidance_steps(route: &RouteResponse, opt: &RouteOption) -> Vec<GuidanceStep> {
    let mut steps = Vec::new();
    if opt.legs.is_empty() {
        return steps;
    }

    // Step 0: Walk to first boarding stop
    let first = &opt.legs[0];
    let first_wm = opt.walk_start.as_ref().map(|w| w.walk_m).unwrap_or(0);
    steps.push(GuidanceStep::WalkToStop {
        title: format!("Walk to {}", first.board_stop),
        target_name: first.board_stop.clone(),
        target_coord: first.board_coord,
        est_walk_m: first_wm,
        note: format!("Naik {} (arah {})", first.route, first.headsign),
    });

    for (li, leg) in opt.legs.iter().enumerate() {
        steps.push(GuidanceStep::RideTransit {
            route: leg.route.clone(),
            category: leg.category.clone(),
            headsign: leg.headsign.clone(),
            board_stop: leg.board_stop.clone(),
            alight_stop: leg.alight_stop.clone(),
            alight_coord: leg.alight_coord,
            num_stops: leg.num_stops,
            est_ride_min: leg.est_ride_min,
        });

        if let Some(td) = opt.transfers_detail.iter().find(|t| t.after_leg == li + 1) {
            let is_wp = td.transfer_type == "waypoint";
            if td.walk_m >= 60 {
                steps.push(GuidanceStep::WalkToStop {
                    title: if is_wp {
                        format!("Stopover {} → {}", td.from_stop, td.to_stop)
                    } else {
                        format!("Walk to {}", td.to_stop)
                    },
                    target_name: td.to_stop.clone(),
                    target_coord: td.to_coord,
                    est_walk_m: td.walk_m,
                    note: td.tap_note.clone(),
                });
            } else {
                steps.push(GuidanceStep::TransferStep {
                    stop_name: td.from_stop.clone(),
                    to_stop: td.to_stop.clone(),
                    coord: td.to_coord,
                    note: td.tap_note.clone(),
                    is_waypoint: is_wp,
                });
            }
        }
    }

    // Final walk to destination if meaningful (> 40 m)
    if let Some(we) = &opt.walk_end {
        if we.walk_m >= 40 {
            steps.push(GuidanceStep::WalkToStop {
                title: format!("Walk to {}", route.destination),
                target_name: route.destination.clone(),
                target_coord: route.destination_coord,
                est_walk_m: we.walk_m,
                note: "Tujuan akhir".to_string(),
            });
        }
    }
    steps
}

impl SavedTripGuidance {
    pub fn start(
        archive: &PmTilesArchive,
        route: RouteResponse,
        selected_opt: usize,
        gps_coord: Option<[f64; 2]>,
        fallback_coord: [f64; 2],
        lang_id: bool,
    ) -> Option<(Self, String)> {
        let opt_idx = selected_opt.min(route.options.len().saturating_sub(1));
        let opt = route.options.get(opt_idx)?;
        let steps = build_guidance_steps(&route, opt);
        if steps.is_empty() {
            return None;
        }
        let state = SavedTripState {
            route,
            selected_opt: opt_idx,
            current_step: 0,
            muted: false,
            lang_id,
        };
        let mut g = Self {
            state,
            steps,
            walk_nav: None,
            approaching_spoken: false,
            arrived_spoken: false,
        };
        let speech = g.activate_current_step(archive, gps_coord, fallback_coord, true);
        Some((g, speech.unwrap_or_default()))
    }

    pub fn from_saved(
        archive: &PmTilesArchive,
        mut state: SavedTripState,
        gps_coord: Option<[f64; 2]>,
        fallback_coord: [f64; 2],
    ) -> Option<Self> {
        let opt_idx = state.selected_opt.min(state.route.options.len().saturating_sub(1));
        let opt = state.route.options.get(opt_idx)?;
        let steps = build_guidance_steps(&state.route, opt);
        if steps.is_empty() {
            return None;
        }
        state.selected_opt = opt_idx;
        state.current_step = state.current_step.min(steps.len() - 1);
        let mut g = Self {
            state,
            steps,
            walk_nav: None,
            approaching_spoken: false,
            arrived_spoken: false,
        };
        let _ = g.activate_current_step(archive, gps_coord, fallback_coord, false);
        Some(g)
    }

    fn current_origin(gps_coord: Option<[f64; 2]>, fallback_coord: [f64; 2]) -> (f64, f64) {
        match gps_coord {
            Some([lon, lat]) if lat > -6.8 && lat < -5.8 && lon > 106.3 && lon < 107.4 => (lon, lat),
            _ => (fallback_coord[0], fallback_coord[1]),
        }
    }

    fn activate_current_step(
        &mut self,
        archive: &PmTilesArchive,
        gps_coord: Option<[f64; 2]>,
        fallback_coord: [f64; 2],
        speak: bool,
    ) -> Option<String> {
        self.approaching_spoken = false;
        self.arrived_spoken = false;
        self.walk_nav = None;
        let idx = self.state.current_step.min(self.steps.len().saturating_sub(1));
        let step = self.steps.get(idx)?.clone();
        let id = self.state.lang_id;
        let step_num = idx + 1;
        let total = self.steps.len();

        let msg = match step {
            GuidanceStep::WalkToStop { target_name, target_coord, .. } => {
                let (from_lon, from_lat) = Self::current_origin(gps_coord, fallback_coord);
                let walk_route = compute_walk_route(
                    archive,
                    from_lon,
                    from_lat,
                    target_coord[0],
                    target_coord[1],
                    &target_name,
                );
                let (mut nav, opening) = WalkNavigator::start(walk_route, id);
                nav.muted = self.state.muted;
                self.walk_nav = Some(nav);
                opening
            }
            GuidanceStep::RideTransit {
                route,
                headsign,
                board_stop,
                alight_stop,
                num_stops,
                est_ride_min,
                ..
            } => {
                if id {
                    format!(
                        "Langkah {step_num} dari {total}. Naik {route} arah {headsign} dari {board_stop}, turun di {alight_stop}, {num_stops} halte, sekitar {est_ride_min} menit."
                    )
                } else {
                    format!(
                        "Step {step_num} of {total}. Board {route} toward {headsign} at {board_stop}, alight at {alight_stop}, {num_stops} stops, about {est_ride_min} minutes."
                    )
                }
            }
            GuidanceStep::TransferStep {
                stop_name,
                to_stop,
                note,
                is_waypoint,
                ..
            } => {
                if is_waypoint {
                    if id {
                        format!("Stopover di {stop_name}. Lanjutkan perjalanan dari {to_stop}.")
                    } else {
                        format!("Stopover at {stop_name}. Continue your trip from {to_stop}.")
                    }
                } else if id {
                    format!("Transit di {stop_name} menuju {to_stop}. {note}.")
                } else {
                    format!("Transfer at {stop_name} to {to_stop}. {note}.")
                }
            }
        };

        if speak && !self.state.muted {
            Some(msg)
        } else {
            None
        }
    }

    pub fn advance_step(
        &mut self,
        archive: &PmTilesArchive,
        delta: isize,
        gps_coord: Option<[f64; 2]>,
        fallback_coord: [f64; 2],
    ) -> Option<String> {
        let next = (self.state.current_step as isize + delta)
            .clamp(0, self.steps.len().saturating_sub(1) as isize) as usize;
        if next == self.state.current_step {
            return None;
        }
        self.state.current_step = next;
        self.activate_current_step(archive, gps_coord, fallback_coord, true)
    }

    pub fn toggle_mute(&mut self) -> bool {
        self.state.muted = !self.state.muted;
        if let Some(nav) = &mut self.walk_nav {
            nav.muted = self.state.muted;
        }
        self.state.muted
    }

    pub fn update_gps(&mut self, archive: &PmTilesArchive, lon: f64, lat: f64) -> Option<String> {
        if let Some(nav) = &mut self.walk_nav {
            nav.muted = self.state.muted;
            return nav.update_gps(archive, lon, lat);
        }
        // Live transit-leg approach & arrival alerts!
        let step = self.steps.get(self.state.current_step)?.clone();
        if let GuidanceStep::RideTransit {
            alight_stop,
            alight_coord,
            ..
        } = step
        {
            let d = haversine_m(lat, lon, alight_coord[1], alight_coord[0]);
            if d <= 160.0 && !self.arrived_spoken {
                self.arrived_spoken = true;
                self.approaching_spoken = true;
                if !self.state.muted {
                    return Some(if self.state.lang_id {
                        format!("Sudah tiba di {alight_stop}. Bersiap turun di halte ini.")
                    } else {
                        format!("Arriving at {alight_stop}. Alight at this stop.")
                    });
                }
            } else if d <= 450.0 && !self.approaching_spoken {
                self.approaching_spoken = true;
                if !self.state.muted {
                    return Some(if self.state.lang_id {
                        format!("Sebentar lagi tiba di {alight_stop}, sekitar {} meter lagi.", d.round() as i32)
                    } else {
                        format!("Approaching {alight_stop}, about {} meters ahead.", d.round() as i32)
                    });
                }
            }
        }
        None
    }

    pub fn walk_polyline(&self) -> Option<&[[f64; 2]]> {
        self.walk_nav.as_ref().map(|n| n.route.polyline.as_slice())
    }

    pub fn target_pin(&self) -> Option<(&str, [f64; 2])> {
        if let Some(nav) = &self.walk_nav {
            return Some((nav.route.target_name.as_str(), nav.route.target_coord));
        }
        match self.steps.get(self.state.current_step)? {
            GuidanceStep::WalkToStop { target_name, target_coord, .. } => Some((target_name.as_str(), *target_coord)),
            GuidanceStep::RideTransit { alight_stop, alight_coord, .. } => Some((alight_stop.as_str(), *alight_coord)),
            GuidanceStep::TransferStep { to_stop, coord, .. } => Some((to_stop.as_str(), *coord)),
        }
    }

    pub fn banner(&self, gps_coord: Option<[f64; 2]>) -> GuidanceBanner {
        let idx = self.state.current_step;
        let total = self.steps.len().max(1);
        if let Some(nav) = &self.walk_nav {
            let b = nav.banner();
            let headline = if b.arrived {
                format!("Arrived • {}", b.target_name)
            } else {
                format!("{} m • {}", b.dist_to_turn_m, b.target_name)
            };
            let sub = format!(
                "Step {}/{} • {} m (~{} min) • {}",
                idx + 1,
                total,
                b.remaining_m,
                b.remaining_min,
                if b.is_street_routed { "Street Nav" } else { "Direct" }
            );
            let eta_label = if b.arrived {
                "Arrived".to_string()
            } else {
                format!("~{} min • {} m", b.remaining_min.max(1), b.remaining_m)
            };
            return GuidanceBanner {
                arrow: b.arrow,
                headline,
                instruction: b.instruction,
                sub,
                eta_label,
                target_name: b.target_name,
                muted: self.state.muted,
                step_idx: idx,
                step_count: total,
                is_walk: true,
            };
        }

        match self.steps.get(idx) {
            Some(GuidanceStep::RideTransit {
                route,
                headsign,
                board_stop,
                alight_stop,
                alight_coord,
                num_stops,
                est_ride_min,
                ..
            }) => {
                let dist_str = match gps_coord {
                    Some([lon, lat]) if lat > -6.8 && lat < -5.8 => {
                        let d = haversine_m(lat, lon, alight_coord[1], alight_coord[0]);
                        if d >= 1000.0 {
                            format!(" • {:.1} km left", d / 1000.0)
                        } else {
                            format!(" • {} m left", d.round() as i32)
                        }
                    }
                    _ => String::new(),
                };
                GuidanceBanner {
                    arrow: "B",
                    headline: format!("{route} → {alight_stop}"),
                    instruction: format!("Naik dari {board_stop} (arah {headsign})"),
                    sub: format!("Step {}/{total} • {num_stops} stops (~{est_ride_min} min){dist_str}", idx + 1),
                    eta_label: format!("~{est_ride_min} min • {num_stops} stops"),
                    target_name: alight_stop.clone(),
                    muted: self.state.muted,
                    step_idx: idx,
                    step_count: total,
                    is_walk: false,
                }
            }
            Some(GuidanceStep::TransferStep {
                stop_name,
                to_stop,
                note,
                is_waypoint,
                ..
            }) => GuidanceBanner {
                arrow: if *is_waypoint { "★" } else { "⇄" },
                headline: if *is_waypoint {
                    format!("Stopover • {stop_name}")
                } else {
                    format!("Transfer • {to_stop}")
                },
                instruction: format!("{stop_name} → {to_stop} ({note})"),
                sub: format!("Step {}/{total} • Saved Trip Guidance", idx + 1),
                eta_label: if *is_waypoint { "Stopover".to_string() } else { "Transfer".to_string() },
                target_name: to_stop.clone(),
                muted: self.state.muted,
                step_idx: idx,
                step_count: total,
                is_walk: false,
            },
            _ => GuidanceBanner {
                arrow: "✓",
                headline: format!("Trip • {}", self.state.route.destination),
                instruction: "Saved trip active".to_string(),
                sub: format!("Step {}/{total}", idx + 1),
                eta_label: "Trip Active".to_string(),
                target_name: self.state.route.destination.clone(),
                muted: self.state.muted,
                step_idx: idx,
                step_count: total,
                is_walk: false,
            },
        }
    }
}

pub fn save_trip_state(storage_dir: &Path, state: &SavedTripState) {
    let _ = std::fs::create_dir_all(storage_dir);
    let tmp = storage_dir.join("saved_trip.json.tmp");
    let dst = storage_dir.join("saved_trip.json");
    if let Ok(json) = serde_json::to_string(state) {
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &dst);
        }
    }
}

pub fn load_trip_state(storage_dir: &Path) -> Option<SavedTripState> {
    let path = storage_dir.join("saved_trip.json");
    let data = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}

pub fn delete_trip_state(storage_dir: &Path) {
    let _ = std::fs::remove_file(storage_dir.join("saved_trip.json"));
}
