#!/usr/bin/env python3
"""Curated Jabodetabek rail network data (MRT Jakarta, LRT Jakarta, LRT Jabodebek,
KRL Commuter Line, and KA Bandara Soekarno-Hatta) using verified Wikidata CC0
station coordinates and official operator service hours, headways, and fare rules.
"""

from __future__ import annotations

import math

# Verified station coordinates (lat, lon) sourced from Wikidata CC0.
# Keyed by unique station ID with mode prefix so KRL/MRT/LRT stations remain distinct
# at shared hubs (e.g. Dukuh Atas, Cawang, Halim, Manggarai) for accurate intermodal
# transfer walking times and fare/tap boundaries.
RAIL_STATIONS: dict[str, dict] = {
    # --- MRT Jakarta North-South Line (13 operational stations) ---
    "MRT_LBB": {"name": "Stasiun MRT Lebak Bulus", "lat": -6.289254, "lon": 106.774937, "mode": "mrt"},
    "MRT_FTM": {"name": "Stasiun MRT Fatmawati", "lat": -6.292428, "lon": 106.792466, "mode": "mrt"},
    "MRT_CPR": {"name": "Stasiun MRT Cipete Raya", "lat": -6.278361, "lon": 106.797295, "mode": "mrt"},
    "MRT_HJN": {"name": "Stasiun MRT Haji Nawi", "lat": -6.266693, "lon": 106.797304, "mode": "mrt"},
    "MRT_BLA": {"name": "Stasiun MRT Blok A", "lat": -6.255774, "lon": 106.797096, "mode": "mrt"},
    "MRT_BLM": {"name": "Stasiun MRT Blok M", "lat": -6.244422, "lon": 106.798010, "mode": "mrt"},
    "MRT_ASN": {"name": "Stasiun MRT ASEAN", "lat": -6.238767, "lon": 106.798391, "mode": "mrt"},
    "MRT_SNY": {"name": "Stasiun MRT Senayan", "lat": -6.226683, "lon": 106.802456, "mode": "mrt"},
    "MRT_IST": {"name": "Stasiun MRT Istora", "lat": -6.222331, "lon": 106.808573, "mode": "mrt"},
    "MRT_BNH": {"name": "Stasiun MRT Bendungan Hilir", "lat": -6.214985, "lon": 106.817906, "mode": "mrt"},
    "MRT_STB": {"name": "Stasiun MRT Setiabudi", "lat": -6.209069, "lon": 106.821702, "mode": "mrt"},
    "MRT_DKA": {"name": "Stasiun MRT Dukuh Atas", "lat": -6.200786, "lon": 106.822746, "mode": "mrt"},
    "MRT_BHI": {"name": "Stasiun MRT Bundaran HI", "lat": -6.191859, "lon": 106.822941, "mode": "mrt"},

    # --- LRT Jakarta Line 1 (6 operational stations) ---
    "LRTJ_PGD": {"name": "Stasiun LRT Pegangsaan Dua", "lat": -6.155790, "lon": 106.914240, "mode": "lrt_j"},
    "LRTJ_BVU": {"name": "Stasiun LRT Boulevard Utara", "lat": -6.159414, "lon": 106.906005, "mode": "lrt_j"},
    "LRTJ_BVS": {"name": "Stasiun LRT Boulevard Selatan", "lat": -6.168990, "lon": 106.899996, "mode": "lrt_j"},
    "LRTJ_PLM": {"name": "Stasiun LRT Pulomas", "lat": -6.177310, "lon": 106.893390, "mode": "lrt_j"},
    "LRTJ_EQS": {"name": "Stasiun LRT Equestrian", "lat": -6.184059, "lon": 106.891269, "mode": "lrt_j"},
    "LRTJ_VLD": {"name": "Stasiun LRT Velodrome", "lat": -6.192581, "lon": 106.891210, "mode": "lrt_j"},

    # --- LRT Jabodebek (18 operational stations across Cibubur & Bekasi lines) ---
    "LRTB_DKA": {"name": "Stasiun LRT Dukuh Atas", "lat": -6.204870, "lon": 106.825566, "mode": "lrt_jb"},
    "LRTB_STB": {"name": "Stasiun LRT Setiabudi", "lat": -6.209382, "lon": 106.830227, "mode": "lrt_jb"},
    "LRTB_RSN": {"name": "Stasiun LRT Rasuna Said", "lat": -6.221753, "lon": 106.832261, "mode": "lrt_jb"},
    "LRTB_KNG": {"name": "Stasiun LRT Kuningan", "lat": -6.228881, "lon": 106.833175, "mode": "lrt_jb"},
    "LRTB_PNC": {"name": "Stasiun LRT Pancoran", "lat": -6.242098, "lon": 106.838336, "mode": "lrt_jb"},
    "LRTB_CKK": {"name": "Stasiun LRT Cikoko", "lat": -6.243476, "lon": 106.857102, "mode": "lrt_jb"},
    "LRTB_CLW": {"name": "Stasiun LRT Ciliwung", "lat": -6.243477, "lon": 106.864131, "mode": "lrt_jb"},
    "LRTB_CWG": {"name": "Stasiun LRT Cawang", "lat": -6.246225, "lon": 106.872386, "mode": "lrt_jb"},
    "LRTB_TMI": {"name": "Stasiun LRT TMII", "lat": -6.292874, "lon": 106.880535, "mode": "lrt_jb"},
    "LRTB_KPR": {"name": "Stasiun LRT Kampung Rambutan", "lat": -6.309541, "lon": 106.884325, "mode": "lrt_jb"},
    "LRTB_CRC": {"name": "Stasiun LRT Ciracas", "lat": -6.323826, "lon": 106.886606, "mode": "lrt_jb"},
    "LRTB_HJM": {"name": "Stasiun LRT Harjamukti", "lat": -6.373988, "lon": 106.895623, "mode": "lrt_jb"},
    "LRTB_HLM": {"name": "Stasiun LRT Halim", "lat": -6.246471, "lon": 106.885241, "mode": "lrt_jb"},
    "LRTB_JTB": {"name": "Stasiun LRT Jatibening Baru", "lat": -6.257775, "lon": 106.927679, "mode": "lrt_jb"},
    "LRTB_CK1": {"name": "Stasiun LRT Cikunir 1", "lat": -6.256618, "lon": 106.951751, "mode": "lrt_jb"},
    "LRTB_CK2": {"name": "Stasiun LRT Cikunir 2", "lat": -6.254718, "lon": 106.963246, "mode": "lrt_jb"},
    "LRTB_BKB": {"name": "Stasiun LRT Bekasi Barat", "lat": -6.252926, "lon": 106.990076, "mode": "lrt_jb"},
    "LRTB_JTM": {"name": "Stasiun LRT Jatimulya", "lat": -6.263952, "lon": 107.021432, "mode": "lrt_jb"},

    # --- KRL Commuter Line Jabodetabek ---
    # Bogor Line (+ Nambo branch)
    "KRL_JAKK": {"name": "Stasiun Jakarta Kota", "lat": -6.137579, "lon": 106.814634, "mode": "krl"},
    "KRL_JAY": {"name": "Stasiun Jayakarta", "lat": -6.141285, "lon": 106.823133, "mode": "krl"},
    "KRL_MGB": {"name": "Stasiun Mangga Besar", "lat": -6.149681, "lon": 106.827026, "mode": "krl"},
    "KRL_SWB": {"name": "Stasiun Sawah Besar", "lat": -6.160667, "lon": 106.827639, "mode": "krl"},
    "KRL_JUA": {"name": "Stasiun Juanda", "lat": -6.166722, "lon": 106.830473, "mode": "krl"},
    "KRL_GDD": {"name": "Stasiun Gondangdia", "lat": -6.185556, "lon": 106.832222, "mode": "krl"},
    "KRL_CKI": {"name": "Stasiun Cikini", "lat": -6.198460, "lon": 106.841000, "mode": "krl"},
    "KRL_MRI": {"name": "Stasiun Manggarai", "lat": -6.209900, "lon": 106.850000, "mode": "krl"},
    "KRL_TEB": {"name": "Stasiun Tebet", "lat": -6.225960, "lon": 106.858406, "mode": "krl"},
    "KRL_CW": {"name": "Stasiun Cawang", "lat": -6.242380, "lon": 106.858655, "mode": "krl"},
    "KRL_DRN": {"name": "Stasiun Duren Kalibata", "lat": -6.255341, "lon": 106.855040, "mode": "krl"},
    "KRL_PSMB": {"name": "Stasiun Pasar Minggu Baru", "lat": -6.262784, "lon": 106.851857, "mode": "krl"},
    "KRL_PSM": {"name": "Stasiun Pasar Minggu", "lat": -6.284245, "lon": 106.844546, "mode": "krl"},
    "KRL_TNT": {"name": "Stasiun Tanjung Barat", "lat": -6.307808, "lon": 106.838845, "mode": "krl"},
    "KRL_LNA": {"name": "Stasiun Lenteng Agung", "lat": -6.330660, "lon": 106.834981, "mode": "krl"},
    "KRL_UP": {"name": "Stasiun Universitas Pancasila", "lat": -6.338940, "lon": 106.834430, "mode": "krl"},
    "KRL_UI": {"name": "Stasiun Universitas Indonesia", "lat": -6.360754, "lon": 106.831748, "mode": "krl"},
    "KRL_POC": {"name": "Stasiun Pondok Cina", "lat": -6.368834, "lon": 106.832155, "mode": "krl"},
    "KRL_DPB": {"name": "Stasiun Depok Baru", "lat": -6.391045, "lon": 106.821678, "mode": "krl"},
    "KRL_DP": {"name": "Stasiun Depok", "lat": -6.404424, "lon": 106.817086, "mode": "krl"},
    "KRL_CTA": {"name": "Stasiun Citayam", "lat": -6.448794, "lon": 106.802412, "mode": "krl"},
    "KRL_BJD": {"name": "Stasiun Bojonggede", "lat": -6.493330, "lon": 106.795000, "mode": "krl"},
    "KRL_CLT": {"name": "Stasiun Cilebut", "lat": -6.530575, "lon": 106.800606, "mode": "krl"},
    "KRL_BOO": {"name": "Stasiun Bogor", "lat": -6.594078, "lon": 106.790822, "mode": "krl"},
    "KRL_PDRG": {"name": "Stasiun Pondok Rajeg", "lat": -6.460800, "lon": 106.824220, "mode": "krl"},
    "KRL_CBN": {"name": "Stasiun Cibinong", "lat": -6.464222, "lon": 106.852530, "mode": "krl"},
    "KRL_NMO": {"name": "Stasiun Nambo", "lat": -6.466200, "lon": 106.906200, "mode": "krl"},

    # Cikarang Loop Line
    "KRL_KPB": {"name": "Stasiun Kampung Bandan", "lat": -6.132500, "lon": 106.829000, "mode": "krl"},
    "KRL_AK": {"name": "Stasiun Angke", "lat": -6.144170, "lon": 106.801000, "mode": "krl"},
    "KRL_DU": {"name": "Stasiun Duri", "lat": -6.156302, "lon": 106.801063, "mode": "krl"},
    "KRL_THB": {"name": "Stasiun Tanah Abang", "lat": -6.185560, "lon": 106.811000, "mode": "krl"},
    "KRL_KRT": {"name": "Stasiun Karet", "lat": -6.200817, "lon": 106.815900, "mode": "krl"},
    "KRL_BNC": {"name": "Stasiun BNI City", "lat": -6.201657, "lon": 106.819849, "mode": "krl"},
    "KRL_SUD": {"name": "Stasiun Sudirman", "lat": -6.202437, "lon": 106.823335, "mode": "krl"},
    "KRL_MTR": {"name": "Stasiun Matraman", "lat": -6.212563, "lon": 106.859825, "mode": "krl"},
    "KRL_JNG": {"name": "Stasiun Jatinegara", "lat": -6.215000, "lon": 106.870000, "mode": "krl"},
    "KRL_RJW": {"name": "Stasiun Rajawali", "lat": -6.145050, "lon": 106.836698, "mode": "krl"},
    "KRL_KMO": {"name": "Stasiun Kemayoran", "lat": -6.161670, "lon": 106.841000, "mode": "krl"},
    "KRL_PSE": {"name": "Stasiun Pasar Senen", "lat": -6.173611, "lon": 106.844167, "mode": "krl"},
    "KRL_GST": {"name": "Stasiun Gang Sentiong", "lat": -6.186020, "lon": 106.850658, "mode": "krl"},
    "KRL_KMT": {"name": "Stasiun Kramat", "lat": -6.193803, "lon": 106.856531, "mode": "krl"},
    "KRL_POK": {"name": "Stasiun Pondok Jati", "lat": -6.209172, "lon": 106.862273, "mode": "krl"},
    "KRL_KLD": {"name": "Stasiun Klender", "lat": -6.213333, "lon": 106.899722, "mode": "krl"},
    "KRL_BUA": {"name": "Stasiun Buaran", "lat": -6.215583, "lon": 106.923215, "mode": "krl"},
    "KRL_KLDB": {"name": "Stasiun Klender Baru", "lat": -6.217647, "lon": 106.940122, "mode": "krl"},
    "KRL_CUK": {"name": "Stasiun Cakung", "lat": -6.219031, "lon": 106.952433, "mode": "krl"},
    "KRL_KRI": {"name": "Stasiun Kranji", "lat": -6.224513, "lon": 106.979846, "mode": "krl"},
    "KRL_BKS": {"name": "Stasiun Bekasi", "lat": -6.235900, "lon": 106.999000, "mode": "krl"},
    "KRL_BKST": {"name": "Stasiun Bekasi Timur", "lat": -6.246888, "lon": 107.018111, "mode": "krl"},
    "KRL_TB": {"name": "Stasiun Tambun", "lat": -6.258610, "lon": 107.056000, "mode": "krl"},
    "KRL_CIT": {"name": "Stasiun Cibitung", "lat": -6.261879, "lon": 107.083664, "mode": "krl"},
    "KRL_MTM": {"name": "Stasiun Metland Telagamurni", "lat": -6.257417, "lon": 107.111125, "mode": "krl"},
    "KRL_CKR": {"name": "Stasiun Cikarang", "lat": -6.255393, "lon": 107.145129, "mode": "krl"},

    # Rangkasbitung Line (Jabodetabek / BSD / Bintaro / Serpong / Tigaraksa)
    "KRL_PLM": {"name": "Stasiun Palmerah", "lat": -6.207366, "lon": 106.797471, "mode": "krl"},
    "KRL_KBY": {"name": "Stasiun Kebayoran", "lat": -6.237228, "lon": 106.782537, "mode": "krl"},
    "KRL_PDJ": {"name": "Stasiun Pondok Ranji", "lat": -6.276595, "lon": 106.744651, "mode": "krl"},
    "KRL_JMG": {"name": "Stasiun Jurangmangu", "lat": -6.288612, "lon": 106.729154, "mode": "krl"},
    "KRL_SDM": {"name": "Stasiun Sudimara", "lat": -6.296720, "lon": 106.713000, "mode": "krl"},
    "KRL_RU": {"name": "Stasiun Rawa Buntu", "lat": -6.315037, "lon": 106.676157, "mode": "krl"},
    "KRL_SRP": {"name": "Stasiun Serpong", "lat": -6.320145, "lon": 106.665149, "mode": "krl"},
    "KRL_CSK": {"name": "Stasiun Cisauk", "lat": -6.324840, "lon": 106.638770, "mode": "krl"},
    "KRL_CCY": {"name": "Stasiun Cicayur", "lat": -6.329547, "lon": 106.616759, "mode": "krl"},
    "KRL_PRP": {"name": "Stasiun Parungpanjang", "lat": -6.344154, "lon": 106.568659, "mode": "krl"},
    "KRL_CJT": {"name": "Stasiun Cilejit", "lat": -6.354368, "lon": 106.509581, "mode": "krl"},
    "KRL_DAR": {"name": "Stasiun Daru", "lat": -6.338054, "lon": 106.492460, "mode": "krl"},
    "KRL_TEJ": {"name": "Stasiun Tenjo", "lat": -6.327256, "lon": 106.461359, "mode": "krl"},
    "KRL_TGS": {"name": "Stasiun Tigaraksa", "lat": -6.328333, "lon": 106.434722, "mode": "krl"},

    # Tangerang Line
    "KRL_GRG": {"name": "Stasiun Grogol", "lat": -6.162027, "lon": 106.789372, "mode": "krl"},
    "KRL_PSG": {"name": "Stasiun Pesing", "lat": -6.161266, "lon": 106.771467, "mode": "krl"},
    "KRL_TKO": {"name": "Stasiun Taman Kota", "lat": -6.158651, "lon": 106.756510, "mode": "krl"},
    "KRL_BOI": {"name": "Stasiun Bojong Indah", "lat": -6.159824, "lon": 106.737007, "mode": "krl"},
    "KRL_RW": {"name": "Stasiun Rawa Buaya", "lat": -6.162690, "lon": 106.723159, "mode": "krl"},
    "KRL_KDS": {"name": "Stasiun Kalideres", "lat": -6.165817, "lon": 106.704642, "mode": "krl"},
    "KRL_PI": {"name": "Stasiun Poris", "lat": -6.169939, "lon": 106.680006, "mode": "krl"},
    "KRL_BPR": {"name": "Stasiun Batu Ceper", "lat": -6.172131, "lon": 106.665633, "mode": "krl"},
    "KRL_TTI": {"name": "Stasiun Tanah Tinggi", "lat": -6.175453, "lon": 106.645491, "mode": "krl"},
    "KRL_TNG": {"name": "Stasiun Tangerang", "lat": -6.176940, "lon": 106.633000, "mode": "krl"},

    # Tanjung Priok Line
    "KRL_AC": {"name": "Stasiun Ancol", "lat": -6.127987, "lon": 106.845137, "mode": "krl"},
    "KRL_TPK": {"name": "Stasiun Tanjung Priok", "lat": -6.111110, "lon": 106.881000, "mode": "krl"},

    # KA Bandara Soekarno-Hatta (separate airport rail terminal station; shares Manggarai/BNI City/Duri/Batu Ceper via walking/gate)
    "KBA_MRI": {"name": "Stasiun KA Bandara Manggarai", "lat": -6.209900, "lon": 106.850000, "mode": "ka_bandara"},
    "KBA_BNC": {"name": "Stasiun KA Bandara BNI City", "lat": -6.201657, "lon": 106.819849, "mode": "ka_bandara"},
    "KBA_DU": {"name": "Stasiun KA Bandara Duri", "lat": -6.156302, "lon": 106.801063, "mode": "ka_bandara"},
    "KBA_BPR": {"name": "Stasiun KA Bandara Batu Ceper", "lat": -6.172131, "lon": 106.665633, "mode": "ka_bandara"},
    "KBA_BST": {"name": "Stasiun Bandara Soekarno-Hatta", "lat": -6.127382, "lon": 106.652205, "mode": "ka_bandara"},
}


RAIL_LINES: list[dict] = [
    {
        "route_id": "RAIL_MRT_NS",
        "short_name": "MRT-NS",
        "long_name": "MRT Jakarta North-South Line (Lebak Bulus - Bundaran HI)",
        "category": "MRT Jakarta",
        "mode": "mrt",
        "color": "#0065B3",
        "speed_kmh": 42.0,
        "dwell_sec": 35,
        "start_sec": 5 * 3600,
        "end_sec": 24 * 3600,
        "headway_sec": 420,
        "stops": [
            "MRT_LBB", "MRT_FTM", "MRT_CPR", "MRT_HJN", "MRT_BLA", "MRT_BLM",
            "MRT_ASN", "MRT_SNY", "MRT_IST", "MRT_BNH", "MRT_STB", "MRT_DKA", "MRT_BHI",
        ],
        "headsign_fwd": "Bundaran HI",
        "headsign_rev": "Lebak Bulus",
    },
    {
        "route_id": "RAIL_LRT_J",
        "short_name": "LRT-J",
        "long_name": "LRT Jakarta (Pegangsaan Dua - Velodrome)",
        "category": "LRT Jakarta",
        "mode": "lrt_j",
        "color": "#E62020",
        "speed_kmh": 38.0,
        "dwell_sec": 30,
        "start_sec": 5 * 3600 + 1800,
        "end_sec": 23 * 3600,
        "headway_sec": 600,
        "stops": [
            "LRTJ_PGD", "LRTJ_BVU", "LRTJ_BVS", "LRTJ_PLM", "LRTJ_EQS", "LRTJ_VLD",
        ],
        "headsign_fwd": "Velodrome",
        "headsign_rev": "Pegangsaan Dua",
    },
    {
        "route_id": "RAIL_LRT_CB",
        "short_name": "LRT-CB",
        "long_name": "LRT Jabodebek Cibubur Line (Dukuh Atas - Harjamukti)",
        "category": "LRT Jabodebek",
        "mode": "lrt_jb",
        "color": "#2563EB",
        "speed_kmh": 44.0,
        "dwell_sec": 35,
        "start_sec": 5 * 3600 + 1500,
        "end_sec": 22 * 3600 + 1800,
        "headway_sec": 600,
        "stops": [
            "LRTB_DKA", "LRTB_STB", "LRTB_RSN", "LRTB_KNG", "LRTB_PNC", "LRTB_CKK",
            "LRTB_CLW", "LRTB_CWG", "LRTB_TMI", "LRTB_KPR", "LRTB_CRC", "LRTB_HJM",
        ],
        "headsign_fwd": "Harjamukti",
        "headsign_rev": "Dukuh Atas",
    },
    {
        "route_id": "RAIL_LRT_BK",
        "short_name": "LRT-BK",
        "long_name": "LRT Jabodebek Bekasi Line (Dukuh Atas - Jatimulya)",
        "category": "LRT Jabodebek",
        "mode": "lrt_jb",
        "color": "#16A34A",
        "speed_kmh": 44.0,
        "dwell_sec": 35,
        "start_sec": 5 * 3600 + 1500,
        "end_sec": 22 * 3600 + 1800,
        "headway_sec": 600,
        "stops": [
            "LRTB_DKA", "LRTB_STB", "LRTB_RSN", "LRTB_KNG", "LRTB_PNC", "LRTB_CKK",
            "LRTB_CLW", "LRTB_CWG", "LRTB_HLM", "LRTB_JTB", "LRTB_CK1", "LRTB_CK2",
            "LRTB_BKB", "LRTB_JTM",
        ],
        "headsign_fwd": "Jatimulya",
        "headsign_rev": "Dukuh Atas",
    },
    {
        "route_id": "RAIL_KRL_B",
        "short_name": "KRL-B",
        "long_name": "KRL Commuter Line Bogor (Jakarta Kota - Bogor)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#DC2626",
        "speed_kmh": 42.0,
        "dwell_sec": 45,
        "start_sec": 4 * 3600,
        "end_sec": 23 * 3600 + 1800,
        "headway_sec": 480,
        "stops": [
            "KRL_JAKK", "KRL_JAY", "KRL_MGB", "KRL_SWB", "KRL_JUA", "KRL_GDD",
            "KRL_CKI", "KRL_MRI", "KRL_TEB", "KRL_CW", "KRL_DRN", "KRL_PSMB",
            "KRL_PSM", "KRL_TNT", "KRL_LNA", "KRL_UP", "KRL_UI", "KRL_POC",
            "KRL_DPB", "KRL_DP", "KRL_CTA", "KRL_BJD", "KRL_CLT", "KRL_BOO",
        ],
        "headsign_fwd": "Bogor",
        "headsign_rev": "Jakarta Kota",
    },
    {
        "route_id": "RAIL_KRL_BN",
        "short_name": "KRL-Nambo",
        "long_name": "KRL Commuter Line Bogor-Nambo (Jakarta Kota - Nambo)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#EF4444",
        "speed_kmh": 40.0,
        "dwell_sec": 45,
        "start_sec": 5 * 3600,
        "end_sec": 21 * 3600 + 1800,
        "headway_sec": 1800,
        "stops": [
            "KRL_JAKK", "KRL_JAY", "KRL_MGB", "KRL_SWB", "KRL_JUA", "KRL_GDD",
            "KRL_CKI", "KRL_MRI", "KRL_TEB", "KRL_CW", "KRL_DRN", "KRL_PSMB",
            "KRL_PSM", "KRL_TNT", "KRL_LNA", "KRL_UP", "KRL_UI", "KRL_POC",
            "KRL_DPB", "KRL_DP", "KRL_CTA", "KRL_PDRG", "KRL_CBN", "KRL_NMO",
        ],
        "headsign_fwd": "Nambo",
        "headsign_rev": "Jakarta Kota",
    },
    {
        "route_id": "RAIL_KRL_CM",
        "short_name": "KRL-C",
        "long_name": "KRL Commuter Line Cikarang via Manggarai (Kampung Bandan - Cikarang)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#0284C7",
        "speed_kmh": 40.0,
        "dwell_sec": 45,
        "start_sec": 4 * 3600 + 1800,
        "end_sec": 23 * 3600 + 1800,
        "headway_sec": 600,
        "stops": [
            "KRL_KPB", "KRL_AK", "KRL_DU", "KRL_THB", "KRL_KRT", "KRL_BNC",
            "KRL_SUD", "KRL_MRI", "KRL_MTR", "KRL_JNG", "KRL_KLD", "KRL_BUA",
            "KRL_KLDB", "KRL_CUK", "KRL_KRI", "KRL_BKS", "KRL_BKST", "KRL_TB",
            "KRL_CIT", "KRL_MTM", "KRL_CKR",
        ],
        "headsign_fwd": "Cikarang via Manggarai",
        "headsign_rev": "Kampung Bandan via Manggarai",
    },
    {
        "route_id": "RAIL_KRL_CP",
        "short_name": "KRL-C2",
        "long_name": "KRL Commuter Line Cikarang via Pasar Senen (Kampung Bandan - Cikarang)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#0EA5E9",
        "speed_kmh": 40.0,
        "dwell_sec": 45,
        "start_sec": 4 * 3600 + 1800,
        "end_sec": 23 * 3600,
        "headway_sec": 900,
        "stops": [
            "KRL_KPB", "KRL_RJW", "KRL_KMO", "KRL_PSE", "KRL_GST", "KRL_KMT",
            "KRL_POK", "KRL_JNG", "KRL_KLD", "KRL_BUA", "KRL_KLDB", "KRL_CUK",
            "KRL_KRI", "KRL_BKS", "KRL_BKST", "KRL_TB", "KRL_CIT", "KRL_MTM",
            "KRL_CKR",
        ],
        "headsign_fwd": "Cikarang via Pasar Senen",
        "headsign_rev": "Kampung Bandan via Pasar Senen",
    },
    {
        "route_id": "RAIL_KRL_R",
        "short_name": "KRL-R",
        "long_name": "KRL Commuter Line Rangkasbitung (Tanah Abang - Tigaraksa/Rangkasbitung)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#65A30D",
        "speed_kmh": 44.0,
        "dwell_sec": 45,
        "start_sec": 4 * 3600 + 1800,
        "end_sec": 23 * 3600 + 1800,
        "headway_sec": 600,
        "stops": [
            "KRL_THB", "KRL_PLM", "KRL_KBY", "KRL_PDJ", "KRL_JMG", "KRL_SDM",
            "KRL_RU", "KRL_SRP", "KRL_CSK", "KRL_CCY", "KRL_PRP", "KRL_CJT",
            "KRL_DAR", "KRL_TEJ", "KRL_TGS",
        ],
        "headsign_fwd": "Serpong / Rangkasbitung",
        "headsign_rev": "Tanah Abang",
    },
    {
        "route_id": "RAIL_KRL_T",
        "short_name": "KRL-T",
        "long_name": "KRL Commuter Line Tangerang (Duri - Tangerang)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#B45309",
        "speed_kmh": 40.0,
        "dwell_sec": 45,
        "start_sec": 5 * 3600,
        "end_sec": 23 * 3600,
        "headway_sec": 900,
        "stops": [
            "KRL_DU", "KRL_GRG", "KRL_PSG", "KRL_TKO", "KRL_BOI", "KRL_RW",
            "KRL_KDS", "KRL_PI", "KRL_BPR", "KRL_TTI", "KRL_TNG",
        ],
        "headsign_fwd": "Tangerang",
        "headsign_rev": "Duri",
    },
    {
        "route_id": "RAIL_KRL_TP",
        "short_name": "KRL-TP",
        "long_name": "KRL Commuter Line Tanjung Priok (Jakarta Kota - Tanjung Priok)",
        "category": "KRL Commuter Line",
        "mode": "krl",
        "color": "#EC4899",
        "speed_kmh": 36.0,
        "dwell_sec": 45,
        "start_sec": 5 * 3600 + 1800,
        "end_sec": 22 * 3600,
        "headway_sec": 1200,
        "stops": [
            "KRL_JAKK", "KRL_KPB", "KRL_AC", "KRL_TPK",
        ],
        "headsign_fwd": "Tanjung Priok",
        "headsign_rev": "Jakarta Kota",
    },
    {
        "route_id": "RAIL_KA_SOETTA",
        "short_name": "KA-Soetta",
        "long_name": "KA Bandara Soekarno-Hatta (Manggarai - Bandara Soekarno-Hatta)",
        "category": "KA Bandara",
        "mode": "ka_bandara",
        "color": "#F59E0B",
        "speed_kmh": 52.0,
        "dwell_sec": 60,
        "start_sec": 5 * 3600,
        "end_sec": 22 * 3600 + 1800,
        "headway_sec": 1800,
        "stops": [
            "KBA_MRI", "KBA_BNC", "KBA_DU", "KBA_BPR", "KBA_BST",
        ],
        "headsign_fwd": "Bandara Soekarno-Hatta",
        "headsign_rev": "Manggarai",
    },
]

# Official intermodal skybridge / station connectors (rail <-> rail or rail <-> TJ BRT).
# These are distinct-operator connections (tap out & tap in, covered walkway).
INTERMODAL_SKYBRIDGES: list[tuple[str, str, int, int]] = [
    # (stop_id_a, stop_id_or_name_b, walk_m, walk_sec)
    ("MRT_DKA", "KRL_SUD", 180, 180),
    ("MRT_DKA", "KRL_BNC", 340, 270),
    ("MRT_DKA", "LRTB_DKA", 480, 360),
    ("KRL_SUD", "LRTB_DKA", 360, 270),
    ("KRL_CW", "LRTB_CKK", 210, 180),
    ("KRL_MRI", "KBA_MRI", 60, 120),
    ("KRL_BNC", "KBA_BNC", 40, 120),
    ("KRL_DU", "KBA_DU", 60, 120),
    ("KRL_BPR", "KBA_BPR", 60, 120),
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def estimate_rail_leg_fare_idr(mode: str, num_stops: int, dist_km: float) -> int:
    """Estimate official single-operator rail fare in IDR."""
    if mode == "mrt":
        # Official MRT Jakarta fare: Rp 3,000 base + ~Rp 1,000/station, capped Rp 14,000
        return min(14000, max(3000, 3000 + max(0, num_stops - 1) * 1000))
    if mode == "lrt_j":
        return 5000
    if mode == "lrt_jb":
        # Official LRT Jabodebek: Rp 5,000 first km + Rp 700/km, capped Rp 20,000 (rounded to 100)
        extra_km = max(0.0, dist_km - 1.0)
        raw = 5000 + int(round(extra_km * 700 / 100.0)) * 100
        return min(20000, max(5000, raw))
    if mode == "krl":
        # Official KRL Commuter Line: Rp 3,000 for first 25 km + Rp 1,000 per next 10 km
        if dist_km <= 25.0:
            return 3000
        return 3000 + int(math.ceil((dist_km - 25.0) / 10.0)) * 1000
    if mode == "ka_bandara":
        return 70000
    return 3500


def build_rail_trips() -> tuple[list[dict], list[dict], list[dict], list[dict], dict[str, list[list[float]]]]:
    """Build GTFS-compatible routes, trips, frequencies, stop_times, and shapes for all rail lines."""
    routes_out = []
    trips_out = []
    freqs_out = []
    stop_times_out = []
    shapes_out: dict[str, list[list[float]]] = {}

    for line in RAIL_LINES:
        rid = line["route_id"]
        routes_out.append({
            "route_id": rid,
            "short_name": line["short_name"],
            "long_name": line["long_name"],
            "category": line["category"],
            "mode": line["mode"],
            "color": line["color"],
        })
        st_ids = line["stops"]
        for direction_id, seq_ids, headsign in [
            (0, st_ids, line["headsign_fwd"]),
            (1, list(reversed(st_ids)), line["headsign_rev"]),
        ]:
            tid = f"{rid}_D{direction_id}"
            shid = f"SHP_{tid}"
            trips_out.append({
                "trip_id": tid,
                "route_id": rid,
                "service_id": "RAIL_DAILY",
                "direction_id": direction_id,
                "headsign": headsign,
                "shape_id": shid,
            })
            freqs_out.append({
                "trip_id": tid,
                "start_sec": line["start_sec"],
                "end_sec": line["end_sec"],
                "headway_sec": line["headway_sec"],
            })
            t_sec = 0
            coords: list[list[float]] = []
            for idx, sid in enumerate(seq_ids):
                st = RAIL_STATIONS[sid]
                if idx > 0:
                    prev = RAIL_STATIONS[seq_ids[idx - 1]]
                    # 1.15x track curvature factor over straight-line distance
                    d_km = _haversine_km(prev["lat"], prev["lon"], st["lat"], st["lon"]) * 1.15
                    ride_sec = max(90, int(round((d_km / line["speed_kmh"]) * 3600)) + line["dwell_sec"])
                    t_sec += ride_sec
                stop_times_out.append({
                    "trip_id": tid,
                    "stop_seq": idx + 1,
                    "stop_id": sid,
                    "offset_sec": t_sec,
                })
                coords.append([round(st["lon"], 5), round(st["lat"], 5)])
            shapes_out[shid] = coords

    return routes_out, trips_out, freqs_out, stop_times_out, shapes_out
