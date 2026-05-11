"""Generate Magpie composition features for the MMX dataset.

This script reads an Excel file containing a ``Compound`` column, converts each
formula to a pymatgen ``Composition``, generates Magpie descriptors with
matminer, renames the generated descriptors to compact ``F_i_j`` codes, and
exports both the feature table and the feature-code mapping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition


DEFAULT_INPUT = "mmx_470_compositions_dft_properties.csv"
DEFAULT_OUTPUT = "Parameters_MMX_with_features.csv"
DEFAULT_MAPPING = "feature_code_mapping.xlsx"
COMPOUND_COLUMN = "Compound"
MAGPIE_PREFIX = "MagpieData "
GROUP_SIZE = 6
CSV_ENCODINGS = ("utf-8", "utf-8-sig", "latin1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Magpie features and rename them to F_i_j codes."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"Input Excel file. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output CSV file with generated features. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--mapping",
        default=DEFAULT_MAPPING,
        help=f"Output Excel file mapping Magpie feature names to codes. Default: {DEFAULT_MAPPING}",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Optional CSV encoding. If omitted, common encodings are tried automatically.",
    )
    return parser.parse_args()


def build_feature_codes(feature_count: int, group_size: int = GROUP_SIZE) -> list[str]:
    """Create compact feature codes such as F_1_1, F_1_2, ..., F_2_1."""
    return [
        f"F_{idx // group_size + 1}_{idx % group_size + 1}"
        for idx in range(feature_count)
    ]


def read_input_table(input_path: Path, encoding: str | None = None) -> pd.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)

    if suffix == ".csv":
        if encoding:
            return pd.read_csv(input_path, encoding=encoding)

        last_error: Exception | None = None
        for candidate_encoding in CSV_ENCODINGS:
            try:
                return pd.read_csv(input_path, encoding=candidate_encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise UnicodeDecodeError(
            "utf-8",
            b"",
            0,
            1,
            f"Unable to decode CSV with encodings: {', '.join(CSV_ENCODINGS)}",
        ) from last_error

    raise ValueError(f"Unsupported input file type: {input_path.suffix}")


def generate_magpie_features(
    input_path: str | Path,
    output_path: str | Path,
    mapping_path: str | Path,
    encoding: str | None = None,
) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)
    mapping_path = Path(mapping_path)

    df = read_input_table(input_path, encoding=encoding)
    if COMPOUND_COLUMN not in df.columns:
        raise ValueError(f"Input file must contain a '{COMPOUND_COLUMN}' column.")
    if "no." in df.columns and "no" not in df.columns:
        df.rename(columns={"no.": "no"}, inplace=True)

    df["composition"] = df[COMPOUND_COLUMN].apply(Composition)

    featurizer = ElementProperty.from_preset("magpie", impute_nan=True)
    df_feat = featurizer.featurize_dataframe(
        df,
        col_id="composition",
        ignore_errors=False,
    )

    magpie_cols = [col for col in df_feat.columns if col.startswith(MAGPIE_PREFIX)]
    codes = build_feature_codes(len(magpie_cols))

    rename_map = dict(zip(magpie_cols, codes))
    df_feat.rename(columns=rename_map, inplace=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)

    df_feat.to_csv(output_path, index=False, encoding="utf-8")

    mapping_df = pd.DataFrame(
        {
            "original_feature_name": magpie_cols,
            "feature_code": codes,
        }
    )
    mapping_df.to_excel(mapping_path, index=False)

    print("Generated files:")
    print(f"  - {output_path}")
    print(f"  - {mapping_path}")


def main() -> None:
    args = parse_args()
    generate_magpie_features(args.input, args.output, args.mapping, args.encoding)


if __name__ == "__main__":
    main()
