# Example predictions (test, LightGBM, alert at risk score >= 90.8)

## True positive: pump PUM-C00 (MFR_C), AC112-P05, 2025-07-19
Risk score **99.9**
- Vibration above type baseline: 4.596
- Temperature above type baseline: 28.04
- Temperature trend: 7.144

## True positive: generator GEN-I00 (MFR_I), AC087-P03, 2025-09-15
Risk score **99.9**
- Vibration above type baseline: 6.551
- Temperature above type baseline: 17.16
- Vibration trend: 2.767

## True positive: pump PUM-C00 (MFR_C), AC146-P00, 2025-11-18
Risk score **99.9**
- Vibration above type baseline: 3.634
- Temperature above type baseline: 15.66
- Vibration trend: 1.029

## False positive: pump PUM-C00 (MFR_C), AC034-P00, 2025-12-08
Risk score **99.9**
- Vibration above type baseline: 2.8
- Temperature above type baseline: 20.39
- Vibration trend: 0.6604

## False negative: actuator ACT-G03 (MFR_G), AC064-P02, 2025-09-27
Risk score **90.3**
- Vibration above type baseline: 1.194
- Cycles since shop visit: 3046
- Vibration trend: 0.2614
