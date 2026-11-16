'''Memory-efficient version of parquet_to_dctr.py.

The input files are processed in chunks of row groups and the events are randomly distributed in buckets saved on disk (split step).
Each bucket is then loaded separately, shuffled, split in train/test and appended to the output files (merge step).
The memory usage is set by --chunk-size and --bucket-size instead of the total number of events.
'''
import os
import math
import shutil
import argparse
from collections import defaultdict

import yaml
import numpy as np
import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from tthbb_spanet import DCTRDataset
from tthbb_spanet.lib.dataset.dctr_dataset import get_njet_reweighting
from ttbb_dctr.lib.data_preprocessing import get_cr_mask, get_datasets_list_by_year


class DCTRChunkProcessor(DCTRDataset):
    '''Apply the same preprocessing as DCTRDataset to one chunk of events at a time.'''
    def __init__(self, cfg):
        self.cfg = cfg
        self.shuffle = False
        self.reweigh = True
        self.has_data = True
        self.label = True
        self.masks = {}
        self.weights = {}
        self.load_config()

    def process(self, df, input_file):
        self.df = self.prepare_input(df, input_file)
        if (not "spanet_output" in self.df.fields) | ("BJetGood" not in self.df.fields):
            self.create_branches()
        assert all(self.df.event.weight[self.df.data == 1] == self.df.event.weight_original[self.df.data == 1]), "Data weights should be equal to the original weights."
        return self.df


class ParquetAppender:
    '''Append awkward arrays to a parquet file, with the same conversion as ak.to_parquet.'''
    def __init__(self, path):
        self.path = path
        self.writer = None
        self.n = 0

    def write(self, array):
        if len(array) == 0:
            return
        names = array.fields
        pa_arrays = [ak.to_arrow(array[name], list_to32=False, string_to32=True, bytestring_to32=True, allow_tensor=False) for name in names]
        pa_fields = [pa.field(name, pa_array.type).with_nullable(isinstance(ak.type(array[name]).type, ak.types.OptionType))
                     for name, pa_array in zip(names, pa_arrays)]
        table = pa.Table.from_batches([pa.RecordBatch.from_arrays(pa_arrays, schema=pa.schema(pa_fields))])
        if self.writer is None:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.writer = pq.ParquetWriter(self.path, table.schema)
        elif not table.schema.equals(self.writer.schema):
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)
        self.n += len(array)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def iterate_chunks(input_file, chunk_size):
    '''Read the parquet file in groups of consecutive row groups with at least `chunk_size` events.'''
    metadata = pq.ParquetFile(input_file).metadata
    row_groups, n = [], 0
    for i in range(metadata.num_row_groups):
        row_groups.append(i)
        n += metadata.row_group(i).num_rows
        if n >= chunk_size:
            yield ak.from_parquet(input_file, row_groups=row_groups)
            row_groups, n = [], 0
    if row_groups:
        yield ak.from_parquet(input_file, row_groups=row_groups)


def concatenate_parquet(input_files, output_file):
    '''Concatenate parquet files with the same schema, one row group at a time.'''
    writer = None
    for input_file in input_files:
        if not os.path.exists(input_file):
            continue
        pf = pq.ParquetFile(input_file)
        if writer is None:
            writer = pq.ParquetWriter(output_file, pf.schema_arrow)
        for i in range(pf.num_row_groups):
            writer.write_table(pf.read_row_group(i))
    if writer is not None:
        writer.close()


def get_masks(df, cfg_cuts):
    if cfg_cuts.get("apply_cr_cuts", True):
        return {k : ak.to_numpy(get_cr_mask(df, v)) for k, v in cfg_cuts.items() if k != "apply_cr_cuts"}
    else:
        return {"baseline" : np.ones(len(df), dtype=bool)}


def njet_bin(njet):
    '''Same binning as get_njet_reweighting_map: 4, 5, 6 and >= 7 jets.'''
    return np.where(njet >= 7, 7, njet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, help="Config file with parameters for data preprocessing and training", required=True)
    parser.add_argument('-o', '--output', type=str, help="Output file path", required=True)
    parser.add_argument('--compute-njet-reweighting', action='store_true', help="Apply 1D reweighting based on the number of jets")
    parser.add_argument('--dry', action='store_true', help="Dry run, do not save the dataset")
    parser.add_argument('--chunk-size', type=int, default=1_000_000, help="Number of events read at a time from the input files")
    parser.add_argument('--bucket-size', type=int, default=5_000_000, help="Number of input events (before cuts) per bucket loaded in memory in the merge step")
    parser.add_argument('--tmp-dir', type=str, default=None, help="Folder for the intermediate files. Default: next to the output file")
    parser.add_argument('--keep-tmp', action='store_true', help="Do not delete the intermediate files at the end")
    parser.add_argument('--seed', type=int, default=None, help="Seed for the random shuffling")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)

    cfg_input = cfg["input"]
    cfg_preprocessing = cfg["preprocessing"]
    cfg_cuts = cfg["cuts"]
    print("Cuts configuration:")
    print(cfg_cuts)

    if cfg["preprocessing"].get("weights", None) is not None:
        cfg_weights = cfg["preprocessing"]["weights"]
    else:
        cfg_weights = {}
    if cfg_weights.get("ttlf_reweighting", None) is not None:
        raise DeprecationWarning("tt+LF reweighting is deprecated. The reweighting of the tt+LF sample should be applied in the inputs.")
    njet_reweighting_map = None
    if args.compute_njet_reweighting:
        if cfg_weights.get("njet_reweighting", None) is not None:
            raise ValueError("njet reweighting already computed and saved in the configuration file. Please remove the --compute-njet-reweighting flag.")
    elif cfg_weights.get("njet_reweighting", None) is not None:
        # Apply a pre-computed njet based reweighting only to the events that need to be reweighted by the DCTR (i.e. ttbb events)
        cfg_njet_reweighting = cfg_weights["njet_reweighting"]
        with open(cfg_njet_reweighting["file"]) as f:
            njet_reweighting_map = yaml.load(f, Loader=yaml.FullLoader)[cfg_njet_reweighting["key"]]

    processor = DCTRChunkProcessor(cfg_preprocessing)
    rng = np.random.default_rng(args.seed)
    write_output = not (args.dry or args.compute_njet_reweighting)

    datasets = get_datasets_list_by_year(cfg_input)
    for year, datasets_by_year in datasets.items():
        print(f"Processing year {year}")
        output = args.output.replace(".parquet", f"_{year}.parquet")
        if args.tmp_dir is None:
            tmp_dir = output.replace(".parquet", "_tmp")
        else:
            tmp_dir = os.path.join(args.tmp_dir, os.path.basename(output).replace(".parquet", "_tmp"))
        n_events = sum(pq.ParquetFile(f).metadata.num_rows for f in datasets_by_year)
        n_buckets = max(1, math.ceil(n_events / args.bucket_size))
        print(f"Total number of events: {n_events}, split in {n_buckets} buckets")
        if write_output:
            if os.path.exists(tmp_dir):
                raise ValueError(f"Folder for intermediate files {tmp_dir} already exists. Please remove it.")
            print(f"Saving intermediate files to: {tmp_dir}")

        # Split step: process the input files in chunks and distribute the events randomly in the buckets
        buckets = defaultdict(dict)
        # Sum of weights per njet bin, to compute the njet reweighting map
        sum_num = defaultdict(lambda: defaultdict(float))
        sum_den = defaultdict(lambda: defaultdict(float))
        for input_file in datasets_by_year:
            print("Reading file: ", input_file)
            for chunk in iterate_chunks(input_file, args.chunk_size):
                df = processor.process(chunk, input_file)
                masks = get_masks(df, cfg_cuts)
                if args.compute_njet_reweighting:
                    njet = njet_bin(ak.to_numpy(ak.num(df.JetGood)))
                    w = ak.to_numpy(df.event.weight)
                    dctr = ak.to_numpy(df.dctr)
                    for name, mask in masks.items():
                        for nj in range(4, 8):
                            sum_num[name][nj] += np.sum(w[mask & (dctr == 1) & (njet == nj)])
                            sum_den[name][nj] += np.sum(w[mask & (dctr == 0) & (njet == nj)])
                if njet_reweighting_map is not None:
                    df = processor.apply_weight(df, get_njet_reweighting(df, njet_reweighting_map, mask=df.dctr == 0))
                if write_output:
                    bucket = rng.integers(n_buckets, size=len(df))
                    for name, mask in masks.items():
                        for b in range(n_buckets):
                            if b not in buckets[name]:
                                buckets[name][b] = ParquetAppender(os.path.join(tmp_dir, name, f"bucket_{b}.parquet"))
                            buckets[name][b].write(df[mask & (bucket == b)])
                del chunk, df
        for buckets_by_mask in buckets.values():
            for appender in buckets_by_mask.values():
                appender.close()

        if args.compute_njet_reweighting:
            reweighting_map_dict = {}
            for name in sum_num.keys():
                reweighting_map = {nj : float(np.float64(sum_num[name][nj]) / sum_den[name][nj]) for nj in range(4, 7)}
                reweighting_map.update({nj : float(np.float64(sum_num[name][7]) / sum_den[name][7]) for nj in range(7, 21)})
                print("1D reweighting map based on the number of jets:")
                print(reweighting_map)
                reweighting_map_dict[name] = reweighting_map
            processor.reweighting_map = reweighting_map_dict
            processor.save_reweighting_map(output.replace(".parquet", "_reweighting_map.yaml"))
        if not write_output:
            continue

        # Merge step: shuffle each bucket and split it in train/test datasets
        for name, buckets_by_mask in buckets.items():
            print(f"Merging {len(buckets_by_mask)} buckets for mask {name}")
            appenders = {dataset : ParquetAppender(os.path.join(tmp_dir, name, f"{dataset}.parquet")) for dataset in ["train", "test"]}
            for b, bucket in buckets_by_mask.items():
                if bucket.n == 0:
                    continue
                df = ak.from_parquet(bucket.path)
                df = df[rng.permutation(len(df))]
                n_train = int((1-processor.test_size)*len(df))
                appenders["train"].write(df[:n_train])
                appenders["test"].write(df[n_train:])
                del df
            for appender in appenders.values():
                appender.close()
            # Save also the full dataset concatenating the train and test datasets
            full_file = os.path.join(tmp_dir, name, "full.parquet")
            concatenate_parquet([appenders["train"].path, appenders["test"].path], full_file)
            n_events_by_dataset = {"train" : appenders["train"].n, "test" : appenders["test"].n}
            n_events_by_dataset["full"] = n_events_by_dataset["train"] + n_events_by_dataset["test"]
            for dataset, n in n_events_by_dataset.items():
                output_file_dataset = output.replace(".parquet", f"_{name}_{dataset}_{n}.parquet")
                processor.check_output(output_file_dataset, ext=".parquet")
                print(f"Saving {dataset} dataset to: {output_file_dataset}")
                shutil.move(os.path.join(tmp_dir, name, f"{dataset}.parquet"), output_file_dataset)

        if not args.keep_tmp:
            shutil.rmtree(tmp_dir)
