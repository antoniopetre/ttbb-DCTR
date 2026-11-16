import yaml
import argparse
import awkward as ak
from omegaconf import OmegaConf
from pathlib import Path
import pandas as pd

from tthbb_spanet import DCTRDataset
from tthbb_spanet.lib.dataset.dctr_dataset import get_njet_reweighting
from ttbb_dctr.lib.data_preprocessing import get_datasets_list, get_cr_mask, get_ttlf_reweighting, get_datasets_list_by_year


def diagnose_spanet_fields(input_folders, exclude_samples=None):
    """Diagnose which datasets have different spanet_output fields."""
    if exclude_samples is None:
        exclude_samples = []
    
    field_mapping = {}
    sample_fields = {}
    with_tthcc = []
    without_tthcc = []
    
    for folder in input_folders:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"Folder {folder} does not exist, skipping...")
            continue
            
        parquet_files = list(folder_path.glob("*.parquet"))
        print(f"\nChecking folder: {folder}")
        print(f"Found {len(parquet_files)} parquet files")
        
        for parquet_file in parquet_files:
            try:
                df = ak.from_parquet(str(parquet_file))
                if "spanet_output" in df.fields:
                    spanet_fields = set(df.spanet_output.fields)
                    sample_name = parquet_file.stem
                    sample_fields[sample_name] = spanet_fields
                    
                    if spanet_fields not in field_mapping.values():
                        field_mapping[len(field_mapping)] = spanet_fields
                    
                    # Track files with/without tthcc
                    if "tthcc" in spanet_fields:
                        with_tthcc.append(sample_name)
                    else:
                        without_tthcc.append(sample_name)
                    
                    print(f"  {parquet_file.name}: {sorted(spanet_fields)}")
            except Exception as e:
                print(f"  Error reading {parquet_file.name}: {e}")
    
    # Report differences
    if len(field_mapping) > 1:
        print(f"\n⚠️  FOUND {len(field_mapping)} DIFFERENT SPANET_OUTPUT SCHEMAS:")
        for idx, fields in field_mapping.items():
            print(f"  Schema {idx}: {sorted(fields)}")
    else:
        print("\n✓ All datasets have the same spanet_output schema")
    
    # Report tthcc presence
    print(f"\n📊 tthcc FIELD STATUS:")
    print(f"  Files WITH tthcc:    {len(with_tthcc)}")
    if with_tthcc and len(with_tthcc) <= 10:
        for f in with_tthcc[:10]:
            print(f"    - {f}")
    
    print(f"  Files WITHOUT tthcc: {len(without_tthcc)}")
    if without_tthcc:
        print(f"  ⚠️  THESE FILES ARE MISSING 'tthcc':")
        for f in without_tthcc:
            print(f"    - {f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, help="Config file with parameters for data preprocessing and training", required=True)
    parser.add_argument('-o', '--output', type=str, help="Output file path", required=True)
    parser.add_argument('--compute-njet-reweighting', action='store_true', help="Apply 1D reweighting based on the number of jets")
    parser.add_argument('--dry', action='store_true', help="Dry run, do not save the dataset")
    parser.add_argument('--diagnose', action='store_true', help="Run schema diagnostic and exit")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)

    cfg_input = cfg["input"]
    cfg_preprocessing = cfg["preprocessing"]
    cfg_cuts = cfg["cuts"]
    
    # Run diagnostics if requested
    if args.diagnose:
        print("Running spanet_output field diagnostics...\n")
        diagnose_spanet_fields(cfg_input["folders"], cfg_input.get("exclude_samples", []))
        exit(0)
    
    print("Cuts configuration:")
    print(cfg_cuts)
    datasets = get_datasets_list_by_year(cfg_input)
    for year, datasets_by_year in datasets.items():
        print(f"Processing year {year}")
        dataset = DCTRDataset(datasets_by_year, cfg_preprocessing, shuffle=True, reweigh=True, has_data=True)
        output = args.output.replace(".parquet", f"_{year}.parquet")
        if cfg["cuts"].get("apply_cr_cuts", True):
        #if "spanet_output" in dataset.df.fields:
            dataset.store_masks({k : get_cr_mask(dataset.df, v) for k, v in cfg_cuts.items() if k != "apply_cr_cuts"})
        else:
            dataset.masks = {"baseline" : ak.ones_like(dataset.df.event.weight, dtype = bool)}
        if cfg["preprocessing"].get("weights", None) is not None:
            cfg_weights = cfg["preprocessing"]["weights"]
        else:
            cfg_weights = {}
        # careful: njet_reweighting computed per year (has to be done for all years together)
        if args.compute_njet_reweighting:
            if cfg_weights.get("njet_reweighting", None) is not None:
                raise ValueError("njet reweighting already computed and saved in the configuration file. Please remove the --compute-njet-reweighting flag.")
            # Apply the tt+LF reweighting before computing the njet reweighting
            if cfg_weights.get("ttlf_reweighting", None) is not None:
                raise DeprecationWarning("tt+LF reweighting is deprecated. The reweighting of the tt+LF sample should be applied in the inputs.")
                #cfg_ttlf_reweighting = cfg_weights["ttlf_reweighting"]
                #dataset.apply_weight(dataset.df, get_ttlf_reweighting(dataset.df, cfg_ttlf_reweighting))
            dataset.compute_njet_weights()
            reweighting_map_file = output.replace(".parquet", "_reweighting_map.yaml")
            dataset.save_reweighting_map(reweighting_map_file)
        else:
            # Apply a pre-computed njet based reweighting if specified in the configuration file
            # This is needed to apply the same reweighting as applied to the training dataset, to the test dataset
            # Apply it only to the events that need to be reweighted by the DCTR (i.e. ttbb events)
            if cfg_weights.get("njet_reweighting", None) is not None:
                cfg_njet_reweighting = cfg_weights["njet_reweighting"]
                with open(cfg_njet_reweighting["file"]) as f:
                    njet_reweighting_map = yaml.load(f, Loader=yaml.FullLoader)[cfg_njet_reweighting["key"]]
                mask_ttbb = dataset.df.dctr == 0
                dataset.apply_weight(dataset.df, get_njet_reweighting(dataset.df, njet_reweighting_map, mask=mask_ttbb))
            # Apply the tt+LF reweighting if specified in the configuration file and update the weights before saving the output
            if cfg_weights.get("ttlf_reweighting", None) is not None:
                raise DeprecationWarning("tt+LF reweighting is deprecated. The reweighting of the tt+LF sample should be applied in the inputs.")
                cfg_ttlf_reweighting = cfg_weights["ttlf_reweighting"]
                mask_ttlf = dataset.df.ttlf == 1
                dataset.apply_weight(dataset.df, get_ttlf_reweighting(dataset.df, cfg_ttlf_reweighting, mask=mask_ttlf))
            if not args.dry:
                dataset.save_all(output)
