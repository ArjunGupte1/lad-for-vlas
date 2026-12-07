"""Export fixed higher-is-preferred FPL label dictionaries, retaining ties."""
import argparse
from .grid_dpo import export


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--output')
    p.add_argument('--thresholds');p.add_argument('--percentile-gap',type=float,default=10)
    a=p.parse_args()
    export(a.root,output=a.output,thresholds_path=a.thresholds,percentile_gap=a.percentile_gap,fpl=True)


if __name__=='__main__': main()
