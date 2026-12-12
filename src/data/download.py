"""Download the public datasets that need no login into data/01_raw/.

Kaggle datasets (kaggle_sqli, kaggle_xss in data_config.yaml) need an account: download them
by hand into data/01_raw/kaggle/.
"""
import urllib.request

from src.config import ROOT, load_config

FILES = {
    "csic/normalTrafficTraining.txt":
        "https://raw.githubusercontent.com/Monkey-D-Groot/Machine-Learning-on-CSIC-2010/master/normalTrafficTraining.txt",
    "csic/anomalousTrafficTest.txt":
        "https://raw.githubusercontent.com/Monkey-D-Groot/Machine-Learning-on-CSIC-2010/master/anomalousTrafficTest.txt",
    "httpparams/payload_full.csv":
        "https://raw.githubusercontent.com/Morzeux/HttpParamsDataset/master/payload_full.csv",
    "fwaf/goodqueries.txt":
        "https://raw.githubusercontent.com/faizann24/Fwaf-Machine-Learning-driven-Web-Application-Firewall/master/goodqueries.txt",
    "fwaf/badqueries.txt":
        "https://raw.githubusercontent.com/faizann24/Fwaf-Machine-Learning-driven-Web-Application-Firewall/master/badqueries.txt",
}


def main():
    raw = ROOT / load_config("data_config")["raw_dir"]
    for rel, url in FILES.items():
        dst = raw / rel
        if dst.exists() and dst.stat().st_size > 0:
            print(f"ok    {rel} (already downloaded)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")  # never leave a half file that looks complete
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"got   {rel} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
