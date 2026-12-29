"""
constants.py

Single Source of Truth for Shared Defaults
---------------------------------------------------------

Holds defaults and constants referenced by multiple modules, or that
resolve inconsistencies between files. Module-specific defaults (query
timeouts, tolerances, etc.) stay in their respective modules.
"""

from astropy.cosmology import FlatLambdaCDM

# ------------------------------------
# Cosmology
# ------------------------------------
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)

# ------------------------------------
# Field of View & Imaging
# ------------------------------------
DEFAULT_FOV_ARCMIN = 6.0         # Zoomed FOV for subcluster-scale images
DEFAULT_FOV_FULL_ARCMIN = 30.0   # Full FOV for wide-field images
DEFAULT_RA_OFFSET_ARCMIN = 0.0   # Image center offset in RA
DEFAULT_DEC_OFFSET_ARCMIN = 0.0  # Image center offset in Dec
DEFAULT_SURVEY = "legacy"        # Photometry survey: "legacy" or "panstarrs"
DEFAULT_COLOR_TYPE = "gr"        # Color band for red sequence: "gr", "ri", "gi"

# ------------------------------------
# X-ray
# ------------------------------------
DEFAULT_XRAY_FILENAME = "comb-adaptimsky-400-1100.fits"  # Standard XMM combined image
DEFAULT_PSF_ARCSEC = 8.0  # PSF smoothing in arcsec

# Archival fallback: when no official X-ray file exists, fetch a quick-look
# image product from the public Chandra/XMM archives (first-look only)
DEFAULT_XRAY_ARCHIVAL = True                          # Enable the archival lookup fallback
DEFAULT_XRAY_ARCHIVAL_PRIORITY = ("xmm", "chandra")   # Mission preference order for the lookup
DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN = 15.0            # Search radius for covering observations (arcmin)
DEFAULT_XRAY_ARCHIVAL_SMOOTH_ARCSEC = 8.0             # Gaussian FWHM applied to the sparse archival counts image (arcsec)
DEFAULT_XRAY_ARCHIVAL_BAND = "soft"                   # XMM energy band: "soft" sums the per-camera 0.5-2 keV
                                                      # products (cluster emission, ~1/4 the particle bg);
                                                      # "full" uses the combined 0.2-12 keV OIMAGE (fallback)

# Contour defaults for archival counts images (keyed by ARCHMISS header card).
# Raw counts images need higher floors / heavier smoothing than the
# exposure-corrected official products the stock defaults were tuned on;
# values tuned on A98/A56/A913 (XMM soft band) and A1127 (Chandra). The XMM
# 12" display smooth is matched to the soft-band count rate (~1/4 of the
# full-band rate). A per-cluster xray.contour_levels tuned away from
# DEFAULT_CONTOUR_LEVELS still wins.
DEFAULT_XRAY_ARCHIVAL_CONTOUR_LEVELS = {
    "XMM": (3.5, 0.0, 12),
    "CHANDRA": (5.0, 0.0, 10),
}
DEFAULT_XRAY_ARCHIVAL_PSF_ARCSEC = {
    "XMM": 12.0,
    "CHANDRA": 16.0,
}

# Point-source masking for archival images. Sources come from the mission's
# own detection lists (XMM: the observation's PPS OBSMLI source list;
# Chandra: CSC 2 via HEASARC), filtered to point-like detections above the
# floors below, then interpolated over during the prep smoothing. The center
# guard protects a compact cool core from ever being masked.
DEFAULT_XRAY_MASK_SOURCES = True                     # Mask cataloged point sources in archival preps
DEFAULT_XRAY_MASK_CENTER_GUARD_ARCMIN = 1.0          # No catalog masking this close to the cluster center
DEFAULT_XRAY_MASK_BCG_GUARD_ARCMIN = 0.75            # ... or this close to any BCG (cluster cores live on BCGs)
DEFAULT_XRAY_MASK_MAX_EXTENT_ARCSEC = 10.0           # Fitted extents above this are real emission: never masked
DEFAULT_XRAY_MASK_RADIUS_ARCSEC = {                  # Base mask radius (PSF core)
    "XMM": 20.0,
    "CHANDRA": 8.0,
}
DEFAULT_XRAY_MASK_OFFAXIS_GROWTH = {                 # Radius growth (arcsec per off-axis arcmin^2)
    "XMM": 0.0,
    "CHANDRA": 0.12,
}
DEFAULT_XRAY_MASK_RADIUS_FLUX_REF = {                # Flux where the mask radius starts growing (erg/s/cm^2)
    "XMM": 5e-14,
    "CHANDRA": 2e-14,
}
DEFAULT_XRAY_MASK_RADIUS_MAX_SCALE = 3.0             # Cap on the flux-driven radius scale factor
DEFAULT_XRAY_MASK_DET_FLOOR = {                      # Detection floor (XMM: EP_DET_ML; Chandra: CSC significance)
    "XMM": 10.0,
    "CHANDRA": 3.0,
}
DEFAULT_XRAY_MASK_FLUX_FLOOR = {                     # Flux floor (erg/s/cm^2; XMM: EP total band, Chandra: CSC broad)
    "XMM": 5e-15,
    "CHANDRA": 2e-15,
}

# Relative exposure flat-field for archival XMM preps: the EPIC counts image
# is divided by the (sensitivity-weighted, median-normalized) sum of the
# per-camera exposure maps, removing chip-gap stripes and vignetting. This is
# a flat-field, not flux calibration — the image stays counts-like at field
# center. Chandra products ship no exposure map, so gaps there are
# interpolated instead.
DEFAULT_XRAY_EXPOSURE_FLATTEN = True   # Divide XMM counts by the relative exposure
DEFAULT_XRAY_MOS_WEIGHT = 0.4          # MOS sensitivity relative to PN (full band)
DEFAULT_XRAY_EXPOSURE_FLOOR = 0.3      # Below this relative exposure: interpolate, don't divide
                                       # (single-MOS wedges at the FoV rim sit near 0.22 — dividing
                                       # them just amplifies noise into a bright rim)
DEFAULT_XRAY_QPB_EXCLUDE_ARCMIN = 6.0  # Cluster region excluded from the particle-level estimate

# ------------------------------------
# Radio
# ------------------------------------
DEFAULT_RADIO_FILENAME = None            # Radio FITS path relative to Radio/ (set per-cluster in config.yaml)
DEFAULT_RADIO_FOV_ARCMIN = None          # Radio overlay zoom FOV in arcmin; None -> cluster.fov
DEFAULT_RADIO_START_SIGMA = 4.0          # Lowest radio contour, in units of sigma above the noise
DEFAULT_RADIO_N_LEVELS = 6               # Number of radio contour levels
DEFAULT_RADIO_CONTOUR_STEP = 2.0         # Geometric ratio between successive radio contour levels
DEFAULT_RADIO_SMOOTH_PIX = 0.0           # Gaussian smoothing (pixels) applied before contouring (0 = none)
DEFAULT_RADIO_COLOR = "#6fdc6f"          # Radio contour color (light green)
DEFAULT_RADIO_LINEWIDTH = 0.7            # Radio contour linewidth (points)
DEFAULT_RADIO_OUTLINE = False            # Draw a contrasting halo stroke behind each radio contour
DEFAULT_RADIO_OUTLINE_COLOR = "black"    # Halo stroke color
DEFAULT_RADIO_OUTLINE_EXTRA = 1.6        # Extra linewidth (points) for the halo stroke beyond the contour
DEFAULT_RADIO_MASK_COMPACT = False       # NaN-mask catalogued compact sources before contouring
DEFAULT_RADIO_MASK_RADIUS_ARCSEC = 30.0  # Floor mask radius per compact source (arcsec)
DEFAULT_RADIO_MASK_SIZE_MULTIPLIER = 1.5 # Mask radius = max(floor, multiplier * source major axis)

# ------------------------------------
# Contours & Density
# ------------------------------------
DEFAULT_CONTOUR_LEVELS = (0.5, 0, 12)  # (n_std_bottom, n_std_top, n_levels) for X-ray contours
DEFAULT_PHOT_LEVELS = 12      # Number of photometric density contour levels
DEFAULT_PHOT_SKIP = 2         # Number of lowest density levels to skip
DEFAULT_BANDWIDTH = 0.1       # KDE bandwidth for galaxy density
DEFAULT_KDE_GRID_SIZE = 300   # Grid resolution (pixels per side) for KDE density evaluation

# ------------------------------------
# Catalog Query
# ------------------------------------
DEFAULT_SEARCH_RADIUS_ARCMIN = 10.0  # Search radius for spectroscopic/photometric queries
DEFAULT_Z_PAD = 0.15  # Padding around cluster redshift for z_min/z_max
DEFAULT_SIMBAD_TIMEOUT = 10  # SIMBAD query timeout (seconds)
DEFAULT_MATCH_TOL_ARCSEC = 3.0  # Cross-match tolerance for spec<->phot and BCG matching (arcsec)

# ------------------------------------
# Red Sequence
# ------------------------------------
DEFAULT_MAG_MIN = 16.0       # Bright-end magnitude cut for red sequence fitting
DEFAULT_COLOR_BAND = 0.15    # Half-width of red sequence color band (mag)
DEFAULT_SIGMA_CLIP = 2.0     # Sigma-clip threshold for the iterative red-sequence line fit
DEFAULT_FIT_MAX_ITER = 10    # Max iterations for the iterative red-sequence line fit

# ------------------------------------
# GMM Fitting
# ------------------------------------
DEFAULT_GMM_MAX_COMPONENTS = 8     # Maximum Gaussian components for BIC selection
DEFAULT_GMM_MIN_GALAXIES = 8      # Minimum galaxies per component to keep
DEFAULT_GMM_BROAD_THRESHOLD = 0.05 # Max sigma to keep a component (field); cluster uses 0.02
GAUSSIAN_SIGMA_MULTIPLIER = 3      # +/- n*sigma window for per-Gaussian fit bounds

# ------------------------------------
# Anderson-Darling Normality Test
# ------------------------------------
DEFAULT_AD_MC_SAMPLES = 9999   # Monte-Carlo resamples for the AD-normality p-value (scipy goodness_of_fit)
DEFAULT_AD_SEED = 1234         # Fixed RNG seed so the Monte-Carlo AD p-value is reproducible run-to-run

# ------------------------------------
# Robust Kinematics (opt-in, robust_sigma)
# ------------------------------------
DEFAULT_CLIP_SIGMA = 3.0          # Velocity clipping threshold, in units of the robust dispersion
DEFAULT_BIWEIGHT_MIN_N = 15       # Biweight scale from this sample size up; gapper below it
DEFAULT_DISPERSION_MIN_N = 5      # Smallest sample that gets a dispersion
DEFAULT_BOOTSTRAP_SAMPLES = 1000  # Bootstrap resamples for the mean-redshift and dispersion errors
DEFAULT_BOOTSTRAP_SEED = 1234     # Fixed RNG seed so the bootstrap errors are reproducible run-to-run

# ------------------------------------
# Imaging
# ------------------------------------
DEFAULT_IMAGE_PIXELS = (802, 800)  # Width, height for HiPS optical image queries

# Prioritized HiPS surveys for optical cutout queries (first valid image wins)
HIPS_SURVEYS = [
    {"name": "PanSTARRS", "hips": "CDS/P/PanSTARRS/DR1/color-i-r-g"},
    {"name": "Legacy Survey", "hips": "CDS/P/DESI-Legacy-Surveys/DR10/color"},
]

# ------------------------------------
# Subcluster Defaults
# ------------------------------------
DEFAULT_RADIUS_ARCMIN = 2.5  # Subcluster member-assignment radius in arcmin

DEFAULT_COLORS = [
    "white", "tab:green", "tab:purple", "tab:cyan", "tab:pink",
    "gold", "tab:orange", "tab:green", "tab:purple", "tab:pink",
]

DEFAULT_LABELS = [
    "1", "2", "3", "4", "5",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
]

# ------------------------------------
# Plotting
# ------------------------------------
DEFAULT_LEGEND_LOC = "upper right"
DEFAULT_SAVE_PLOTS = True
DEFAULT_SHOW_PLOTS = False
DEFAULT_DPI = 600                  # Resolution of images inside saved figures (dots per inch)
DEFAULT_SCREEN_DPI = 200           # Resolution of figures shown on screen (dots per inch)
DEFAULT_CMAP_XRAY = "magma"        # Colormap for X-ray surface-brightness images
DEFAULT_CMAP_DENSITY = "inferno"   # Colormap for galaxy-density contour fills
DEFAULT_MARKER_SIZE_BCG = 64       # BCG marker area (points^2); 8 pt across
DEFAULT_MARKER_SIZE_MEMBER = 4     # Subcluster member marker area (points^2)
DEFAULT_MARKER_SIZE_REDSHIFT = 9   # Marker area for members colored by redshift (points^2)
DEFAULT_CONTOUR_LINEWIDTH = 0.7    # X-ray and density contour linewidth (points)
DEFAULT_MAP_CONTOUR_LINEWIDTH = 0.6   # The same, under points on a white background

# Figures are drawn at their printed width, so these are sizes on the page
COLUMN_WIDTH_IN = 3.39             # One journal column (AASTeX v7, Open Journal)
TEXT_WIDTH_IN = 7.10               # Both columns
LABEL_SIZE_PT = 10.0               # Axis labels
TICK_SIZE_PT = 9.0                 # Tick labels and panel names
SMALL_SIZE_PT = 8.0                # Legends, insets, and notes
HISTOGRAM_HEIGHT_IN = 0.50         # Mean height of the tallest bars in a stack of histograms
NAME_STRIP_IN = 0.19               # Room for a panel's name above its tallest bar
REDSHIFT_MARGIN_IN = 0.18          # Right margin that fits half of a label at the end of a redshift axis

# ------------------------------------
# Pipeline
# ------------------------------------
PIPELINE_STAGES = ("spec", "phot", "matching", "redseq", "subclusters", "xray", "radio")

# ------------------------------------
# Coordinates
# ------------------------------------
COORDINATE_FRAME = "icrs"  # Default sky frame for SkyCoord construction
FWHM_TO_SIGMA = 2.355      # Gaussian FWHM -> sigma divisor (2*sqrt(2*ln2))

# ------------------------------------
# Standard Catalog Column Names
# ------------------------------------
COL_RA = "RA"
COL_DEC = "Dec"
COL_Z = "z"
COL_SIGMA_Z = "sigma_z"
COL_SPEC_SOURCE = "spec_source"
COL_PHOT_SOURCE = "phot_source"
