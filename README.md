# STDA


```
main.py
config.py                          # settings
stda/
  models/
    spatiotemporal_tw.py
    positional.py
    gate_att.py
    mffn.py
    block.py
```

## Usage

```
python main.py --data new_event_salt.xlsx
```

`--data` accepts a 772-column `.xlsx`/`.csv` table or a `.npz` file (`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`, or raw `X_trials`, `Y_trials`, `trial_names`).

## Requirements

See `requirements.txt` (PyTorch).
