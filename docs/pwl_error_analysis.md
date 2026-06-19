# PWL Approximation Error

Error is measured against the true activation function in FP64/Numpy.

- INT PWL uses all 256 int8 inputs by default. Real input is `x_int * 2^-power_bit`.
- FP PWL uses a dense real grid over `[-8, 8]`.

## INT PWL

| act | segments | power_bit | MSE | RMSE | MAE | p95 abs | p99 abs | max abs | source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| silu | 8 | 4 | 1.18539779e-03 | 3.44296064e-02 | 2.76708770e-02 | 6.88168162e-02 | 7.80185187e-02 | 8.08078010e-02 | `local_fit` |
| silu | 8 | 5 | 5.80619572e-04 | 2.40960489e-02 | 1.78472566e-02 | 5.34020697e-02 | 6.19294140e-02 | 6.46409008e-02 | `local_fit` |
| silu | 8 | 6 | 1.63035678e-04 | 1.27685425e-02 | 9.86479632e-03 | 2.58021185e-02 | 3.42407214e-02 | 3.78417969e-02 | `local_fit` |
| silu | 16 | 4 | 3.62263027e-04 | 1.90332085e-02 | 1.57605810e-02 | 3.23017426e-02 | 3.25383237e-02 | 3.25533296e-02 | `local_fit` |
| silu | 16 | 5 | 5.80466540e-05 | 7.61883547e-03 | 6.60763361e-03 | 1.31021879e-02 | 1.49655229e-02 | 1.66553076e-02 | `local_fit` |
| silu | 16 | 6 | 6.91531619e-05 | 8.31583802e-03 | 7.25880711e-03 | 1.31184072e-02 | 1.43411797e-02 | 1.56683549e-02 | `local_fit` |
| gelu | 8 | 4 | 3.66015257e-05 | 6.04991948e-03 | 2.99438490e-03 | 1.63722885e-02 | 2.08559380e-02 | 2.41657130e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_7.json` |
| gelu | 8 | 5 | 7.21782261e-05 | 8.49577696e-03 | 5.88914066e-03 | 1.73179218e-02 | 2.34149944e-02 | 2.41657130e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_7.json` |
| gelu | 8 | 6 | 1.11042635e-04 | 1.05376769e-02 | 8.36963109e-03 | 2.03156650e-02 | 2.40063432e-02 | 2.42121890e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_7.json` |
| gelu | 16 | 4 | 9.05540900e-06 | 3.00922066e-03 | 1.59986419e-03 | 6.97808280e-03 | 1.06810343e-02 | 1.40935298e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_15.json` |
| gelu | 16 | 5 | 1.62837310e-05 | 4.03531053e-03 | 3.06762025e-03 | 8.28222509e-03 | 1.05913411e-02 | 1.40935298e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_15.json` |
| gelu | 16 | 6 | 1.06797725e-05 | 3.26799212e-03 | 2.74957244e-03 | 6.29785371e-03 | 7.96082698e-03 | 1.02497171e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_15.json` |
| hswish | 8 | 4 | 1.67138047e-04 | 1.29281881e-02 | 6.90714518e-03 | 2.96223958e-02 | 3.73372396e-02 | 3.90625000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_7.json` |
| hswish | 8 | 5 | 3.33430142e-04 | 1.82600696e-02 | 1.38238271e-02 | 3.17382812e-02 | 3.86311849e-02 | 3.90625000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_7.json` |
| hswish | 8 | 6 | 4.45437928e-04 | 2.11054004e-02 | 1.81287130e-02 | 3.72009277e-02 | 3.89546712e-02 | 3.90625000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_7.json` |
| hswish | 16 | 4 | 9.12240810e-06 | 3.02033245e-03 | 1.50426229e-03 | 7.16145833e-03 | 1.04166667e-02 | 1.56250000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_15.json` |
| hswish | 16 | 5 | 1.91544079e-05 | 4.37657491e-03 | 3.05938721e-03 | 8.34147135e-03 | 1.27685547e-02 | 1.56250000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_15.json` |
| hswish | 16 | 6 | 2.10896445e-05 | 4.59234629e-03 | 3.82486979e-03 | 7.81250000e-03 | 9.85717773e-03 | 1.15152995e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_15.json` |

## FP Coefficient PWL

| act | segments | MSE | RMSE | MAE | p95 abs | p99 abs | max abs | source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| silu | 8 | 1.82466686e-04 | 1.35080230e-02 | 1.04914220e-02 | 2.57328811e-02 | 3.83394027e-02 | 4.33470025e-02 | `local_fit` |
| silu | 16 | 6.30927663e-05 | 7.94309551e-03 | 5.57750153e-03 | 1.56161741e-02 | 2.59255793e-02 | 2.98817653e-02 | `local_fit` |
| gelu | 8 | 3.61061623e-05 | 6.00884034e-03 | 2.95191273e-03 | 1.62993493e-02 | 2.19250979e-02 | 2.42170334e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_7.json` |
| gelu | 16 | 8.15888035e-06 | 2.85637539e-03 | 1.53048111e-03 | 6.82655823e-03 | 1.00625538e-02 | 1.43126787e-02 | `gqa:/home/GQA-LUT/pretrained/gelu_pwl_15.json` |
| hswish | 8 | 1.66126497e-04 | 1.28890068e-02 | 6.88903039e-03 | 2.96332344e-02 | 3.79957737e-02 | 3.90625000e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_7.json` |
| hswish | 16 | 9.20804924e-06 | 3.03447677e-03 | 1.51745655e-03 | 7.25009955e-03 | 1.05626741e-02 | 1.56226563e-02 | `gqa:/home/GQA-LUT/pretrained/hswish_pwl_15.json` |
