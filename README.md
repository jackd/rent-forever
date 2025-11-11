# Retirement Savings

This gist is a re-implementation/critical review of [this case study](https://www.actuaries.asn.au/research-analysis/why-buying-a-home-is-far-better-than-renting).

The [article](article.md) contains some critical analysis.

Images for the article are generated in [run.py](run.py) with the following commands.

```bash
# base
python run.py --merge-figures
# like
python run.py --owner-saves-excess --savings-use-super --merge-figures
# realistic_maintenance
python run.py --owner-saves-excess --savings-use-super --ongoing-initial=5600 --ongoing-inflation=0.035
# realistic maintenance, 8% super return
python run.py --owner-saves-excess --savings-use-super --ongoing-initial=5600 --ongoing-inflation=0.035 --super-return-rate=0.08
# realistic maintenance, 8% super return, -1% interest, +1% capital return, rental inflation consistent with capital appreciation
python run.py --owner-saves-excess --savings-use-super --ongoing-initial=5600 --ongoing-inflation=0.045 --super-return-rate=0.08 --interest-rate=0.055 --home-value-inflation=0.045
```
