from extractors import _vin_is_valid, _vin_with_correct_check_digit

bad = "KMHD84LCELU092587"
fixed = _vin_with_correct_check_digit(bad)
print("bad valid?", _vin_is_valid(bad))
print("fixed:", fixed, "valid?", _vin_is_valid(fixed))
