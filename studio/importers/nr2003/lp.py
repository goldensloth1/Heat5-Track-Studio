"""NR2003 .lp line path files (AI lines): header u16 3, u16 1, u32 n; n records of 6 float32.

Point i sits at dlong = 3.0 m x i exactly (n = ceil(lap / 3)). Columns: 0 = the line's speed in units of 90 mph
(x 40.2336 = m/s: Bathurst's line laps in 2:06, Detroit's in 85.6 s against its 84.98 s record, Pyongyang's in 62 s),
1 = its rate of change, 2 = dlat (m, + = left of travel), 3 = d(dlat)/d(dlong), 4 = the length of the step ALONG THE LINE
(3.0 m only where the line runs parallel to the reference line at dlat 0; 1.5 - 4.5 m in corners), 5 = 0.
(Until 2026-11-13 the reader took the median of column 4 as the dlong step: Bathurst's line then ran 14 m long by the
end of the lap.)
"""
import struct
import numpy as np

STEP = 3.0
SPEED_UNIT = 40.2336          # 90 mph in m/s


def read_lp(buf, lap=None):
    ver, sub, n = struct.unpack_from("<HHI", buf, 0)
    a = np.frombuffer(buf, "<f4", count=n * 6, offset=8).reshape(n, 6).astype(np.float64)
    step = STEP
    if lap and not (0 <= n * STEP - lap < 2 * STEP):          # a line that isn't on the 3 m grid: spread it over the lap
        step = lap / n
    return dict(dlong=np.arange(n) * step, dlat=a[:, 2], slope=a[:, 3], pace=a[:, 0], speed=a[:, 0] * SPEED_UNIT,
                path=a[:, 4], step=step, n=n)
