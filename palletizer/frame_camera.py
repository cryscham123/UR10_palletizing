"""USB scrcpy 화면 게시자가 저장한 최신 프레임만 읽는다. 장치/로봇 제어 없음."""
from pathlib import Path
import json
import hashlib
import math
import time

import cv2
import numpy as np


class FrameCamera:
    def __init__(self, frame_path, max_age_s=2.0, expected_size=(1920, 1080), load_native=False):
        self.load_native=bool(load_native)
        self.native_frame=None
        self.expected_size=tuple(expected_size)
        self.path=Path(frame_path)
        self.status=self.path.with_suffix('.json')
        self.max_age_s=float(max_age_s)
        self.last_timestamp=None
        self.metadata={}

    def read(self, wait_new=False):
        deadline=time.monotonic()+self.max_age_s
        while True:
            image,timestamp=self._read_current()
            if not wait_new or timestamp != self.last_timestamp:
                self.last_timestamp=timestamp
                return image
            if time.monotonic() >= deadline:
                raise RuntimeError('USB 카메라의 새 프레임을 받지 못했습니다')
            time.sleep(.02)

    def _read_current(self):
        for _ in range(10):
            result=self._read_pair()
            if result is not None:
                return result
            time.sleep(.01)
        raise RuntimeError('USB 카메라 프레임/메타데이터 정합 실패')

    def _read_pair(self):
        try:
            status=json.loads(self._read_retry(self.status).decode('utf-8'))
            if not status.get('valid'):
                raise RuntimeError('USB 카메라 창이 닫혔거나 가려졌습니다')
            timestamp=float(status['captured_unix_s'])
            age=time.time()-timestamp
            if not math.isfinite(age) or age<-.5 or age>self.max_age_s:
                raise RuntimeError('USB 카메라 프레임 갱신이 멈췄습니다')
            raw=self._read_retry(self.path)
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (self.expected_size[1],self.expected_size[0]):
                raise RuntimeError('USB 카메라 이미지가 잘못됐습니다')
            native=None
            if self.load_native and status.get('raw_path'):
                native_path=Path(status['raw_path'])
                native_status=json.loads(self._read_retry(native_path.with_suffix('.json')).decode('utf-8'))
                native_raw=self._read_retry(native_path)
                if (not native_status.get('valid') or native_status.get('sequence')!=status.get('sequence')
                    or native_status.get('captured_unix_s')!=timestamp
                    or native_status.get('normalized_image_sha256')!=status.get('image_sha256')
                    or hashlib.sha256(native_raw).hexdigest()!=status.get('raw_image_sha256')):
                    return None
                native=cv2.imdecode(np.frombuffer(native_raw,np.uint8),cv2.IMREAD_COLOR)
                expected=status.get('capture_resolution')
                if native is None or not expected or list(native.shape[:2])!=[expected[1],expected[0]]:
                    raise RuntimeError('4K 원본 해상도 또는 이미지가 잘못됐습니다')
            after=json.loads(self._read_retry(self.status).decode('utf-8'))
            if after.get('captured_unix_s') != status.get('captured_unix_s'):
                return None
            if status.get('image_sha256') and hashlib.sha256(raw).hexdigest()!=status['image_sha256']:
                return None
            self.native_frame=native
            self.metadata=status
            return image,timestamp
        except (OSError,ValueError,KeyError,cv2.error) as exc:
            raise RuntimeError('USB 카메라 게시 프레임을 읽을 수 없습니다') from exc

    @staticmethod
    def _read_retry(path, attempts=25):
        """게시자가 파일을 바꿔 끼우는 순간 Windows가 잠깐 읽기를 거부하므로 다시 시도한다."""
        for attempt in range(attempts):
            try:
                return path.read_bytes()
            except PermissionError:
                if attempt == attempts-1:
                    raise
                time.sleep(.02)

    def close(self):
        pass
