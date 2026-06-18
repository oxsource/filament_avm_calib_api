# opencv_server.py
from flask import Flask, request, jsonify
import zipfile
import tempfile
import os
import numpy as np
import cv2

app = Flask(__name__)

class FisheyeCalibrator:
    def __init__(self, grid_size=(11,8), image_size=(1280,960)):
        self.grid_size = grid_size
        self.image_size = image_size
        self.object_points = []
        self.image_points = []
        self.K = np.eye(3, dtype=np.float64)
        self.D = np.zeros((4,1), dtype=np.float64)
        self.rvecs = []
        self.tvecs = []

    @staticmethod
    def extract_zip(zip_file_path):
        tmp_dir = tempfile.mkdtemp(prefix="extract_")
        with zipfile.ZipFile(zip_file_path, 'r') as zf:
            zf.extractall(tmp_dir)
        return tmp_dir

    @staticmethod
    def list_csv(dir_path):
        files = []
        for f in os.listdir(dir_path):
            if f.startswith("corners_") and f.endswith(".csv"):
                files.append(os.path.join(dir_path, f))
        files.sort()
        return files

    @staticmethod
    def load_corners_from_csv(file_path):
        points = []
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        x = float(parts[0])
                        y = float(parts[1])
                        points.append([x, y])
                    except:
                        continue
        return np.array(points, dtype=np.float64).reshape(-1, 1, 2)

    @staticmethod
    def generate_object_points(grid_size):
        grid_w, grid_h = grid_size
        obj_pts = []
        for y in range(grid_h):
            for x in range(grid_w):
                obj_pts.append([x, y, 0.0])
        return np.array(obj_pts, dtype=np.float64).reshape(1, -1, 3)

    def load_data_from_zip(self, zip_file_path):
        tmp_dir = self.extract_zip(zip_file_path)
        csv_files = self.list_csv(tmp_dir)
        if not csv_files:
            raise ValueError("No corners CSV found in zip")

        base_obj_points = self.generate_object_points(self.grid_size)
        for f in csv_files:
            corners = self.load_corners_from_csv(f)
            if corners is None or len(corners) == 0:
                continue
            self.image_points.append(corners)
            self.object_points.append(base_obj_points)

        if len(self.image_points) == 0:
            raise ValueError("No valid CSV data found")

    def calibrate(self):
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        rms, self.K, self.D, self.rvecs, self.tvecs = cv2.fisheye.calibrate(
            self.object_points, self.image_points, self.image_size,
            self.K, self.D, self.rvecs, self.tvecs, flags, criteria
        )
        return rms, self.K, self.D

"""
curl -s -X POST http://localhost:9080/fisheye/calibrate \
  -F "image=1280x960" \
  -F "grid=11x8" \
  -F "intrinsic=@/home/moks/Downloads/intrinsic.zip" | jq
"""
@app.route("/fisheye/calibrate", methods=["POST"])
def calibrate_fisheye_endpoint():
    try:
        if "intrinsic" not in request.files:
            return jsonify({"error": "Missing file"}), 400

        zip_file = request.files["intrinsic"]
        tmp_zip = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        zip_file.save(tmp_zip.name)

        image_str = request.form.get("image", "1280x960")
        grid_str = request.form.get("grid", "11x8")
        try:
            img_w, img_h = map(int, image_str.lower().replace("x"," ").split())
            grid_w, grid_h = map(int, grid_str.lower().replace("x"," ").split())
        except:
            return jsonify({"error": "Invalid image or grid size"}), 400

        calibrator = FisheyeCalibrator(grid_size=(grid_w, grid_h), image_size=(img_w, img_h))
        calibrator.load_data_from_zip(tmp_zip.name)
        rms, K, D = calibrator.calibrate()

        return jsonify({
            "rms": float(rms),
            "focus": [float(K[0,0]), float(K[1,1])],
            "center": [float(K[0,2]), float(K[1,2])],
            "coeffs": D.flatten().tolist(),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/echo", methods=["GET"])
def echo():
    return jsonify({"status": "ok", "msg": "Hi from OpenCV Server!"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9080)


