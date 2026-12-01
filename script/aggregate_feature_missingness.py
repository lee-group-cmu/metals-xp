"""
Stream every features partition and count non-null values per column (for the data-feature table).
Output: {data_dir}/feature_missingness.csv with columns feature, n_rows, n_missing, pct_missing.
"""
import glob
import os
import time
from multiprocessing import Pool

import pandas as pd
import pyarrow.parquet as pq

from metalsxp.paths import get_paths

PATHS = get_paths()
PART = PATHS['partitions_dir']
OUT = f"{PATHS['data_dir']}/feature_missingness.csv"


def process(name):
    t = pq.read_table(f'{PART}/features/{name}')
    df = t.to_pandas()
    return len(df), df.isna().sum()


if __name__ == '__main__':
    names = sorted(os.path.basename(x) for x in glob.glob(f'{PART}/features/*.parquet'))
    print(f'{len(names)} partitions', flush=True)
    n_rows, n_missing, t0 = 0, None, time.time()
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        for i, (n, miss) in enumerate(pool.imap_unordered(process, names), 1):
            n_rows += n
            n_missing = miss if n_missing is None else n_missing.add(miss, fill_value=0)
            if i % 200 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s rows {n_rows:,}', flush=True)
    out = pd.DataFrame({'feature': n_missing.index, 'n_rows': n_rows, 'n_missing': n_missing.values.astype('int64')})
    out['pct_missing'] = 100 * out['n_missing'] / out['n_rows']
    out.to_csv(OUT, index=False)
    print(f'saved {OUT}; {n_rows:,} rows')
