# Example predictions (test period, LightGBM)

Alert threshold: risk score >= 91.5

## Example 1: True positive — removal caught

- Component `SN002263` at position `AC055-P00`, snapshot 2025-10-29
- Risk score **99.9** (alert: yes); actual outcome: unscheduled removal within 30 cycles
- Top reasons (SHAP):
  1. Vibration 2.48 above the fleet baseline for this component type
  2. Temperature 23.2 °C above the fleet baseline
  3. Vibration trending up (+0.427 per snapshot)

| component_type | part_number | manufacturer | aircraft_id | cycles_since_shop_visit | vibration | vibration_dev | vibration_slope5 | temp_dev | faults_major_30d | faults_minor_30d | n_sensors_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pump | PUM-C00 | MFR_C | AC055 | 1734.00 | 5.49 | 2.48 | 0.43 | 23.25 | 3.00 | 4.00 | 0 |

## Example 2: True positive — removal caught

- Component `SN001100` at position `AC027-P02`, snapshot 2025-07-23
- Risk score **99.9** (alert: yes); actual outcome: unscheduled removal within 30 cycles
- Top reasons (SHAP):
  1. Vibration 3.00 above the fleet baseline for this component type
  2. Temperature 19.6 °C above the fleet baseline
  3. Vibration trending up (+0.727 per snapshot)

| component_type | part_number | manufacturer | aircraft_id | cycles_since_shop_visit | vibration | vibration_dev | vibration_slope5 | temp_dev | faults_major_30d | faults_minor_30d | n_sensors_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| actuator | ACT-C00 | MFR_C | AC027 | 3628.00 | 5.00 | 3.00 | 0.73 | 19.55 | 1.00 | 1.00 | 0 |

## Example 3: True positive — removal caught

- Component `SN005275` at position `AC128-P06`, snapshot 2025-11-18
- Risk score **99.9** (alert: yes); actual outcome: unscheduled removal within 30 cycles
- Top reasons (SHAP):
  1. Vibration 1.00 above the fleet baseline for this component type
  2. Temperature 13.0 °C above the fleet baseline
  3. Last fault code 0 day(s) ago

| component_type | part_number | manufacturer | aircraft_id | cycles_since_shop_visit | vibration | vibration_dev | vibration_slope5 | temp_dev | faults_major_30d | faults_minor_30d | n_sensors_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| valve | VAL-I01 | MFR_I | AC128 | 3859.00 | 2.01 | 1.00 | 0.09 | 13.02 | 2.00 | 3.00 | 0 |

## Example 4: False positive — alert, but no removal within 30 cycles

- Component `SN005240` at position `AC127-P05`, snapshot 2025-11-20
- Risk score **99.9** (alert: yes); actual outcome: no removal
- Top reasons (SHAP):
  1. Vibration 3.31 above the fleet baseline for this component type
  2. Temperature 18.3 °C above the fleet baseline
  3. Vibration trending up (+0.756 per snapshot)

| component_type | part_number | manufacturer | aircraft_id | cycles_since_shop_visit | vibration | vibration_dev | vibration_slope5 | temp_dev | faults_major_30d | faults_minor_30d | n_sensors_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pump | PUM-B01 | MFR_B | AC127 | 785.00 | 6.32 | 3.31 | 0.76 | 18.27 | 0.00 | 3.00 | 0 |

## Example 5: False negative — removal missed (highest-scoring snapshot of that event)

- Component `SN001921` at position `AC047-P00`, snapshot 2025-11-04
- Risk score **90.2** (alert: no); actual outcome: unscheduled removal within 30 cycles
- Top reasons (SHAP):
  1. Vibration sensor not reporting (missing data)
  2. Last fault code 0 day(s) ago
  3. Not enough recent vibration readings to see a trend

| component_type | part_number | manufacturer | aircraft_id | cycles_since_shop_visit | vibration | vibration_dev | vibration_slope5 | temp_dev | faults_major_30d | faults_minor_30d | n_sensors_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pump | PUM-C00 | MFR_C | AC047 | 1447.00 | nan | nan | nan | nan | 1.00 | 1.00 | 3 |
