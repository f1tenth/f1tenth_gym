import unittest

import numpy as np

from f110_gym.envs.base_classes import RaceCar


class LidarOriginTest(unittest.TestCase):
    def test_opponent_range_from_sensor(self):
        # Exercise the opponent pass without initializing a shared track map.
        car = RaceCar.__new__(RaceCar)
        car.params = {"length": 2., "width": 1.}
        car.scan_angles = np.array([-0.3, 0., 0.3])
        car.state = np.zeros(7)
        for heading, offset in [(0., 0.), (0., 0.4), (np.pi / 2, 0.4)]:
            with self.subTest(heading=heading, offset=offset):
                car.lidar_dist = offset
                car.state[4] = heading
                car.opp_poses = np.array([[5 * np.cos(heading), 5 * np.sin(heading), heading]])
                result = car.ray_cast_agents(np.full(3, 30.))
                np.testing.assert_allclose(result, [30., 4. - offset, 30.])


if __name__ == '__main__':
    unittest.main()
