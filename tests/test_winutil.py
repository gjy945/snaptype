import unittest

from snaptype.region import Region
from snaptype.winutil import PhysicalMonitor, logical_rect_to_region


class RegionTests(unittest.TestCase):
    def test_mss_dict_and_round_trip(self):
        region = Region(left=560, top=595, width=640, height=115, screen="\\\\.\\DISPLAY1")
        self.assertEqual(
            region.as_mss(), {"left": 560, "top": 595, "width": 640, "height": 115}
        )
        self.assertEqual(Region.from_dict(region.to_dict()), region)

    def test_invalid_dict_returns_none(self):
        self.assertIsNone(Region.from_dict({"left": 0, "top": 0, "width": 0, "height": 10}))
        self.assertIsNone(Region.from_dict({"bad": 1}))
        self.assertIsNone(Region.from_dict("nope"))

    def test_fits_inside_requires_full_containment(self):
        monitors = [PhysicalMonitor("\\\\.\\DISPLAY1", 0, 0, 1920, 1080)]
        self.assertTrue(Region(0, 0, 100, 100).fits_inside(monitors))
        self.assertTrue(Region(1820, 980, 100, 100).fits_inside(monitors))
        self.assertFalse(Region(1900, 0, 100, 50).fits_inside(monitors))
        self.assertFalse(Region(-1, 0, 50, 50).fits_inside(monitors))

    def test_fits_inside_secondary_monitor_with_negative_origin(self):
        monitors = [
            PhysicalMonitor("\\\\.\\DISPLAY1", 0, 0, 1920, 1080),
            PhysicalMonitor("\\\\.\\DISPLAY2", -1920, 0, 1920, 1080),
        ]
        self.assertTrue(Region(-1900, 20, 100, 50).fits_inside(monitors))
        self.assertFalse(Region(-2000, 20, 100, 50).fits_inside(monitors))


class DpiMappingTests(unittest.TestCase):
    def test_125_percent_scaling(self):
        monitor = PhysicalMonitor("\\\\.\\DISPLAY1", 0, 0, 1920, 1080)
        region = logical_rect_to_region(
            monitor.name, monitor, (448, 476, 512, 92), 1.25, (1536, 864)
        )
        self.assertEqual(region, Region(560, 595, 640, 115, "\\\\.\\DISPLAY1"))

    def test_100_percent_scaling_secondary_negative_origin(self):
        monitor = PhysicalMonitor("\\\\.\\DISPLAY2", -1920, 0, 1920, 1080)
        region = logical_rect_to_region(
            monitor.name, monitor, (100.4, 50, 200, 60), 1.0, (1920, 1080)
        )
        self.assertEqual(region, Region(-1820, 50, 200, 60, "\\\\.\\DISPLAY2"))

    def test_rect_is_clamped_to_screen(self):
        monitor = PhysicalMonitor("\\\\.\\DISPLAY1", 0, 0, 1920, 1080)
        region = logical_rect_to_region(
            monitor.name, monitor, (-20, -10, 200, 100), 1.25, (1536, 864)
        )
        self.assertIsNotNone(region)
        self.assertEqual((region.left, region.top), (0, 0))
        self.assertEqual((region.width, region.height), (225, 113))

    def test_degenerate_rect_returns_none(self):
        monitor = PhysicalMonitor("\\\\.\\DISPLAY1", 0, 0, 1920, 1080)
        self.assertIsNone(
            logical_rect_to_region(monitor.name, monitor, (10, 10, 0, 30), 1.25, (1536, 864))
        )
        self.assertIsNone(
            logical_rect_to_region(monitor.name, monitor, (2000, 10, 50, 30), 1.25, (1536, 864))
        )


if __name__ == "__main__":
    unittest.main()
