import json
import unittest

from worker import InvalidBatch, parse_nasa_csv, parse_sensor_csv, parse_weather_json


class WorkerTransformTests(unittest.TestCase):
    def test_nasa_csv_validation_and_frp_classification(self):
        payload = (
            b"latitude,longitude,acq_date,acq_time,satellite,instrument,confidence,frp,daynight\n"
            b"40.1,-120.2,2026-12-25,0915, N,VIIRS,h,12.5,D\n"
            b"999,-120.2,2026-12-25,0916,N,VIIRS,h,12.5,D\n"
        )
        rows = parse_nasa_csv(payload)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][-1], "Medium")
        self.assertEqual(rows[0][3], "0915")

    def test_weather_json_multi_location(self):
        payload = json.dumps([
            {
                "latitude": 40.0,
                "longitude": -120.0,
                "hourly": {
                    "time": ["2026-12-25T01:00"],
                    "temperature_2m": [10.0],
                    "relative_humidity_2m": [45],
                    "precipitation": [0.0],
                    "wind_speed_10m": [12.0],
                    "wind_direction_10m": [270],
                },
            }
        ]).encode("utf-8")
        rows = parse_weather_json(payload)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0:2], (40.0, -120.0))
        self.assertEqual(rows[0][3], 10.0)

    def test_sensor_csv_deduplicates_same_record(self):
        payload = (
            b"sensor_id,observed_at,latitude,longitude,temperature_c,humidity_pct,wind_speed_kmh,precipitation_mm\n"
            b"CA-1,2026-12-25T08:00:00-08:00,40,-120,18.4,38,12.5,0\n"
            b"CA-1,2026-12-25T08:00:00-08:00,40,-120,18.4,38,12.5,0\n"
        )
        rows = parse_sensor_csv(payload)
        self.assertEqual(len(rows), 1)

    def test_rejects_unexpected_weather_payload(self):
        with self.assertRaises(InvalidBatch):
            parse_weather_json(b'{"error":true}')


if __name__ == "__main__":
    unittest.main()
