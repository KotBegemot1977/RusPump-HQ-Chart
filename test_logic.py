import numpy as np
from app import calculate_pump_coeffs, pump_curve_func, calculate_network_coeffs, network_curve_func, find_operating_point

def test_pump_logic():
    # 1. Test Pump Coeffs
    # Curve: H = 100 - 0.002 * Q^2 (a=0, b=-0.002, c=0, d=100)
    points = [
        (0, 100),
        (50, 95),   # 100 - 0.002*2500 = 100 - 5 = 95
        (100, 80),  # 100 - 0.002*10000 = 100 - 20 = 80
        (150, 55)   # 100 - 0.002*22500 = 100 - 45 = 55
    ]
    
    coeffs = calculate_pump_coeffs(points)
    print(f"Coeffs: {coeffs}")
    
    # Check if close to expected [0, -0.002, 0, 100]
    # Note: numerical solution might give small non-zero values for a and c
    expected = [0, -0.002, 0, 100]
    assert np.allclose(coeffs, expected, atol=1e-5), f"Coeffs mismatch: {coeffs}"
    print("Pump coeffs calculation: PASSED")

    # 2. Test Network Coeffs
    # H_st = 20, Point (100, 60) -> 60 = 20 + S * 100^2 -> 40 = S * 10000 -> S = 0.004
    S = calculate_network_coeffs(20, 100, 60)
    print(f"S: {S}")
    assert abs(S - 0.004) < 1e-6, f"S mismatch: {S}"
    print("Network coeffs calculation: PASSED")

    # 3. Test Operating Point
    # Pump: H = 100 - 0.002 Q^2
    # Net: H = 20 + 0.004 Q^2
    # Intersection: 100 - 0.002 Q^2 = 20 + 0.004 Q^2
    # 80 = 0.006 Q^2 -> Q^2 = 80 / 0.006 = 13333.33 -> Q = 115.47
    
    def p_func(Q): return pump_curve_func(Q, coeffs)
    def n_func(Q): return network_curve_func(Q, 20, S)
    
    Q_op, H_op = find_operating_point(p_func, n_func)
    print(f"Operating Point: Q={Q_op}, H={H_op}")
    
    expected_Q = np.sqrt(80/0.006)
    assert abs(Q_op - expected_Q) < 0.1, f"Operating Point Q mismatch: {Q_op} vs {expected_Q}"
    print("Operating Point calculation: PASSED")

if __name__ == "__main__":
    try:
        test_pump_logic()
        print("ALL TESTS PASSED")
    except Exception as e:
        print(f"TEST FAILED: {e}")
