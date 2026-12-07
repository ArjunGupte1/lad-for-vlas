"""Freeze metric percentile tie thresholds from a chosen calibration manifest."""
import argparse
from .pairwise import fit_thresholds
from .storage import Dataset, atomic_json, output_path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--manifest',default='generation/trajectories.jsonl')
    p.add_argument('--percentile-gap',type=float,default=10)
    p.add_argument('--output')
    a=p.parse_args();ds=Dataset(a.root)
    result=fit_thresholds(ds.rows(a.manifest),ds.json('config.json'),a.percentile_gap)
    result.update(source_manifest=a.manifest,dataset_root=ds.root)
    atomic_json(output_path(a.root,a.output,'calibration/tie_thresholds.json'),result)


if __name__=='__main__': main()
