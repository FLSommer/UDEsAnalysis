import numpy as np
import h5py
import pytest

# Passe den Import an:
from analysis.c01_ERROR_CALC import ErrorCalc


def write_traj_h5(path, trajectories: dict, include_parameter=True):
    """
    Write trajectory data to an HDF5 file.

    Parameters
    ----------
    path : str
        Output file path.
    trajectories : dict
        Mapping of trajectory keys to arrays (shape (T,3) or (T,6)).
    include_parameter : bool, optional
        If True, include a dummy "Parameter" dataset.

    Notes
    -----
    - Only the first three columns (x, y, z) are typically used.
    - Keys must be strings (e.g., "1", "2", ...).
    """
    with h5py.File(path, "w") as f:
        if include_parameter:
            f.create_dataset("Parameter", data=np.array([0.0]))
        for k, arr in trajectories.items():
            f.create_dataset(str(k), data=np.asarray(arr))


@pytest.fixture
def ec():
    return ErrorCalc()


def test_calc_max_euclidean_distance(ec):
    """
    Test maximum Euclidean norm computation.

    Notes
    -----
    - Verifies correct maximum distance for a simple trajectory.
    - Expected result: 5.0 (3-4-5 triangle).
    """
    x = np.array([0.0, 3.0])
    y = np.array([0.0, 4.0])
    z = np.array([0.0, 0.0])
    # Normen: [0, 5] => max = 5
    assert ec.calc_max_euclidean_distance(x, y, z) == pytest.approx(5.0)


def test_calc_relative_euclidian_distance_normalized(ec):
    # Referenz: max_l2 = 10 (bei (10,0,0))
    x_ref = np.array([0.0, 10.0])
    y_ref = np.array([0.0, 0.0])
    z_ref = np.array([0.0, 0.0])

    # Prediction: beim 2. Punkt um 1 daneben => abs diff = 1 => rel = 0.1
    x = np.array([0.0, 9.0])
    y = np.array([0.0, 0.0])
    z = np.array([0.0, 0.0])

    dist = ec.calc_relative_euclidian_distance(x_ref, y_ref, z_ref, x, y, z)
    assert dist[0] == pytest.approx(0.0)
    assert dist[1] == pytest.approx(0.1)


def test_calc_relative_euclidian_distance_max_l2_zero(ec):
    """
    Test normalized relative Euclidean distance computation.

    Notes
    -----
    - Checks correct normalization by maximum reference norm.
    - Verifies zero error at identical point and scaled error at offset point.
    """
    x_ref = np.array([0.0, 0.0])
    y_ref = np.array([0.0, 0.0])
    z_ref = np.array([0.0, 0.0])

    x = np.array([1.0, 2.0])
    y = np.array([0.0, 0.0])
    z = np.array([0.0, 0.0])

    dist = ec.calc_relative_euclidian_distance(x_ref, y_ref, z_ref, x, y, z)
    assert dist == [-1.0, -1.0]


def test_calc_max_distances(ec):
    """
    Test extraction of maximum values from distance sequences.

    Notes
    -----
    - Verifies that the maximum of each sequence is correctly returned.
    """
    distances = [
        [0.0, 0.2, 0.1],
        [0.0, 0.4, 0.3],
    ]
    assert ec.calc_max_distances(distances) == [0.2, 0.4]


def test_find_best_and_worst_trajectory(ec):
    """
    Test extraction of maximum values from distance sequences.

    Notes
    -----
    - Verifies that the maximum of each sequence is correctly returned.
    """
    distances = [
        [0.0, 0.2, 0.1], 
        [0.0, 0.4, 0.3],  
        [0.0, 0.25, 0.2], 
    ]
    best_val, best_key = ec.find_best_trajectory(distances)
    worst_val, worst_key = ec.find_worst_trajectory(distances)

    assert best_val == pytest.approx(0.2)
    assert best_key == "1"
    assert worst_val == pytest.approx(0.4)
    assert worst_key == "2"


def test_calc_average_max_pointwise_distances(ec):
    """
    Test mean of maximum distances across trajectories.

    Notes
    -----
    - Verifies correct averaging of per-trajectory maxima.
    """
    distances = [
        [0.0, 0.2, 0.1],  # max=0.2
        [0.0, 0.4, 0.3],  # max=0.4
    ]
    assert ec.calc_average_max_pointwise_distances(distances) == pytest.approx((0.2 + 0.4) / 2)


def test_analyse_one_trajectory(ec):
    """
    Test statistics computation for a single trajectory.

    Notes
    -----
    - Verifies correct min, max, and mean values for a selected trajectory.
    """
    distances = [
        [0.0, 0.2, 0.1],
        [0.5, 0.4, 0.3],
    ]
    mn, mx, av = ec.analyse_one_trajectory("2", distances)
    assert mn == pytest.approx(0.3)
    assert mx == pytest.approx(0.5)
    assert av == pytest.approx((0.5 + 0.4 + 0.3) / 3)


def test_calc_max_with_particle_number_ignores_first_entry(ec):
    """
    Test statistics computation for a single trajectory.

    Notes
    -----
    - Verifies correct min, max, and mean values for a selected trajectory.
    """
    distances = [
        [999.0, 0.2, 0.1],  
        [0.0,   0.4, 0.3], 
    ]
    max_dist, particle = ec.calc_max_with_particle_number(distances)
    assert max_dist == pytest.approx(0.4)
    assert particle == "2"


def test_calc_min_with_particle_number_ignores_first_entry(ec):
    """
    Test minimum distance selection ignoring the first timestep.

    Notes
    -----
    - Verifies that the first entry is excluded from the min calculation.
    - Ensures correct trajectory index is returned.
    """
    distances = [
        [999.0, 0.2, 0.1],  # min über [1:] = 0.1
        [0.0,   0.4, 0.3],  # min über [1:] = 0.3
    ]
    min_dist, particle = ec.calc_min_with_particle_number(distances)
    assert min_dist == pytest.approx(0.1)
    assert particle == "1"


def test_calc_error_keys_reads_hdf5_and_computes(tmp_path, ec):
    """
    Test HDF5-based error computation for selected and automatic keys.

    Notes
    -----
    - Writes small synthetic HDF5 trajectory files.
    - Verifies correct distance computation for explicit keys.
    - Checks that empty key list processes all trajectories.
    """
    ref_path = tmp_path / "ref.h5"
    pred_path = tmp_path / "pred.h5"

    ref_traj = np.array([
        [0.0, 0.0, 0.0, 0, 0, 0],
        [10.0, 0.0, 0.0, 0, 0, 0],
    ])

    pred_traj = np.array([
        [0.0, 0.0, 0.0, 0, 0, 0],
        [9.0, 0.0, 0.0, 0, 0, 0],
    ])

    write_traj_h5(ref_path, {"1": ref_traj, "2": ref_traj}, include_parameter=True)
    write_traj_h5(pred_path, {"1": pred_traj, "2": pred_traj}, include_parameter=True)

    dists = ec.calc_error_keys(["1"], str(pred_path), str(ref_path))
    assert len(dists) == 1
    assert dists[0][0] == pytest.approx(0.0)
    assert dists[0][1] == pytest.approx(0.1)

    dists_all = ec.calc_error_keys([], str(pred_path), str(ref_path))
    assert len(dists_all) == 2

def test_error_calc_routine_1_returns_consistent_values(tmp_path, ec):
    """
    Test full error analysis routine for consistency.

    Notes
    -----
    - Uses synthetic trajectories with known errors.
    - Verifies correct identification of best and worst trajectories.
    - Checks consistency of average distance computation.
    """
    ref_path = tmp_path / "ref.h5"
    pred_path = tmp_path / "pred.h5"
    info_path = tmp_path / "info.txt"


    ref1 = np.array([[0,0,0,0,0,0],[1,0,0,0,0,0]], float)
    pred1 = ref1.copy()

    ref2 = np.array([[0,0,0,0,0,0],[1,0,0,0,0,0]], float)
    pred2 = np.array([[0,0,0,0,0,0],[0.5,0,0,0,0,0]], float)

    write_traj_h5(ref_path, {"1": ref1, "2": ref2}, include_parameter=True)
    write_traj_h5(pred_path, {"1": pred1, "2": pred2}, include_parameter=True)

    avg, min_dist, min_key, max_dist, max_key = ec.error_calc_routine_1(
        str(pred_path), str(ref_path), str(info_path), write_output=False
    )

    assert min_key == "1"
    assert min_dist == pytest.approx(0.0)
    assert max_key == "2"
    assert max_dist == pytest.approx(0.5)

    assert avg == pytest.approx(0.25)


def test_error_calc_routine_1_writes_info_file(tmp_path, ec):
    """
    Test that error analysis writes expected content to file.

    Notes
    -----
    - Runs full analysis with file output enabled.
    - Verifies presence of key strings in the generated file.
    """
    ref_path = tmp_path / "ref.h5"
    pred_path = tmp_path / "pred.h5"
    info_path = tmp_path / "info.txt"

    ref = np.array([[0,0,0,0,0,0],[1,0,0,0,0,0]], float)
    pred = np.array([[0,0,0,0,0,0],[0.5,0,0,0,0,0]], float)

    write_traj_h5(ref_path, {"1": ref}, include_parameter=True)
    write_traj_h5(pred_path, {"1": pred}, include_parameter=True)

    ec.error_calc_routine_1(
        str(pred_path), str(ref_path), str(info_path),
        title="TestRun", open_mode="w", write_output=True
    )

    text = info_path.read_text(encoding="utf-8")
    assert "TestRun" in text
    assert "Average-Distance" in text
    assert "Number of worst trajectory" in text