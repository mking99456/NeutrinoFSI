from pathlib import Path
from pypdf import PdfReader, PdfWriter

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PLOT_DIR = Path("plots/inclusive_topologies")

OUTPUT = Path("Inclusive_Topology_Comparisons.pdf")

ENERGIES = [70, 118, 162, 239, 330]

THRESHOLDS = [0, 5, 10, 20, 30, 50]

PLOT_TYPES = [
    (
        "exclusive_topologies",
        "Exclusive topology heatmaps",
    ),
    (
        "multiplicities",
        "Particle multiplicity distributions",
    ),
    (
        "pn_correlation",
        "Proton-neutron correlations",
    ),
]

# Raise an error if any expected plots are missing.
STRICT = True

# --------------------------------------------------
# Construct ordered list of input files
# --------------------------------------------------

records = []
missing = []

for plot_type, section_title in PLOT_TYPES:

    for energy in sorted(ENERGIES):

        for threshold in sorted(THRESHOLDS):

            path = (
                PLOT_DIR
                / f"threshold_{threshold}MeV"
                / f"KE_{energy}MeV"
                / f"{plot_type}.pdf"
            )

            if not path.is_file():
                missing.append(path)
                continue

            records.append(
                (section_title, energy, threshold, path)
            )

# --------------------------------------------------
# Validate input completeness
# --------------------------------------------------

if missing:

    print(f"\nMissing {len(missing)} expected plots:")

    for path in missing:
        print(f"  {path}")

    if STRICT:
        raise RuntimeError(
            "Missing input PDFs. "
            "Set STRICT=False to assemble available plots."
        )

if not records:
    raise RuntimeError("No input PDFs found.")

print(f"\nFound {len(records)} input PDFs.")

# --------------------------------------------------
# Assemble PDF with nested bookmarks
# --------------------------------------------------

writer = PdfWriter()

current_section = None
current_energy = None

section_bookmark = None
energy_bookmark = None

for section, energy, threshold, path in records:

    reader = PdfReader(path)

    if len(reader.pages) != 1:
        raise RuntimeError(
            f"Expected exactly one page in {path}, "
            f"found {len(reader.pages)}"
        )

    # Page index before appending
    page_index = len(writer.pages)

    writer.add_page(reader.pages[0])

    # Level 1: plot type
    if section != current_section:

        section_bookmark = writer.add_outline_item(
            section,
            page_index,
        )

        current_section = section
        current_energy = None

    # Level 2: incident pion KE
    if energy != current_energy:

        energy_bookmark = writer.add_outline_item(
            f"Incident KE = {energy} MeV",
            page_index,
            parent=section_bookmark,
        )

        current_energy = energy

    # Level 3: final-state particle KE threshold
    writer.add_outline_item(
        f"Threshold = {threshold} MeV",
        page_index,
        parent=energy_bookmark,
    )

    print(
        f"Page {page_index + 1:3d} | "
        f"{section:38s} | "
        f"KE = {energy:3d} MeV | "
        f"threshold = {threshold:2d} MeV"
    )

# --------------------------------------------------
# Save and verify
# --------------------------------------------------

writer.add_metadata({
    "/Title": "Inclusive Pion Absorption Topology Comparisons",
    "/Subject": (
        "Generator comparisons as a function of "
        "incident pion KE and final-state KE threshold"
    ),
})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Write to a temporary file first.
tmp = OUTPUT.with_suffix(".tmp.pdf")

with tmp.open("wb") as f:
    writer.write(f)

# Confirm output page count before replacing final file.
actual_pages = len(PdfReader(tmp).pages)

if actual_pages != len(records):
    raise RuntimeError(
        f"Unexpected page count: {actual_pages}"
    )

tmp.replace(OUTPUT)

print(f"\nSaved: {OUTPUT.resolve()}")
print(f"Total pages: {actual_pages}")
print(f"File size: {OUTPUT.stat().st_size / 1e6:.2f} MB")