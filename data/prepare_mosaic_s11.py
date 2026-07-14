#!/usr/bin/env python3
"""
预处理脚本：将 raw_data/dataset.parquet 转换为训练所需的格式。
- topology_flat (1058 int8) → topology_mosaic (metadata: shape=[2,23,23])
- s_real + s_imag → S11 幅度 s11_mag (181 float32)

输出:
  data/train_mosaic_s11.parquet  (12162 rows)
  data/val_mosaic_s11.parquet    (3040 rows)
  data/test_mosaic_s11.parquet   (5 rows)
"""
import sys
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = "data/raw_data/dataset.parquet"
OUT_DIR = "data"
TRAIN_OUT = os.path.join(OUT_DIR, "train_mosaic_s11.parquet")
VAL_OUT = os.path.join(OUT_DIR, "val_mosaic_s11.parquet")
TEST_OUT = os.path.join(OUT_DIR, "test_mosaic_s11.parquet")

N_SAMPLES = 15207
N_TEST = 5
TRAIN_RATIO = 0.8
N_FREQ = 181
N_S_PARAMS = 4  # S11, S12, S21, S22 per freq
S11_IDX = 0
TOPO_SIZE = 1058

META_TOPO_SHAPE = "[2, 23, 23]"
META_TOPO_DTYPE = "int8"
META_S11_SHAPE = "[181,]"
META_S11_DTYPE = "float32"


def _build_metadata():
    return {
        b"topology_mosaic_shape": META_TOPO_SHAPE.encode(),
        b"topology_mosaic_dtype": META_TOPO_DTYPE.encode(),
        b"s11_mag_shape": META_S11_SHAPE.encode(),
        b"s11_mag_dtype": META_S11_DTYPE.encode(),
        b"description": b"S11 magnitude from RI, 0-90GHz, 181 points",
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Reading {SRC} ...")
    table = pq.read_table(SRC)
    assert table.num_rows == N_SAMPLES, f"Expected {N_SAMPLES} rows, got {table.num_rows}"

    topo_col = table.column("topology_flat")
    s_real_col = table.column("s_real")
    s_imag_col = table.column("s_imag")

    n = table.num_rows
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)

    test_idx = idx[:N_TEST]
    rest_idx = idx[N_TEST:]

    n_rest = len(rest_idx)
    n_train = int(n_rest * TRAIN_RATIO)
    train_idx = rest_idx[:n_train]
    val_idx = rest_idx[n_train:]

    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    def process(indices, name):
        topo_list = []
        s11_list = []

        for i in indices:
            topo = topo_col[i].as_py()
            s_real = np.array(s_real_col[i].as_py(), dtype=np.float32)
            s_imag = np.array(s_imag_col[i].as_py(), dtype=np.float32)

            s_real_2d = s_real.reshape(N_FREQ, N_S_PARAMS)
            s_imag_2d = s_imag.reshape(N_FREQ, N_S_PARAMS)

            s11_re = s_real_2d[:, S11_IDX]
            s11_im = s_imag_2d[:, S11_IDX]
            s11_mag = np.sqrt(s11_re ** 2 + s11_im ** 2).astype(np.float32)

            topo_list.append(topo)
            s11_list.append(s11_mag.tolist())

        arr_topo = pa.array(topo_list, type=pa.list_(pa.int8(), TOPO_SIZE))
        arr_s11 = pa.array(s11_list, type=pa.list_(pa.float32(), N_FREQ))

        out_table = pa.Table.from_arrays(
            [arr_topo, arr_s11],
            names=["topology_mosaic", "s11_mag"],
        )
        out_table = out_table.replace_schema_metadata(_build_metadata())

        out_path = os.path.join(OUT_DIR, f"{name}_mosaic_s11.parquet")
        pq.write_table(out_table, out_path, compression="zstd")
        print(f"Saved {out_path} ({len(indices)} rows)")

    process(train_idx, "train")
    process(val_idx, "val")
    process(test_idx, "test")

    print("Done.")


if __name__ == "__main__":
    main()
