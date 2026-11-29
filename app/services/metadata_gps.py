"""EXIF GPS 解析与同坐标系距离核验，无外部地图服务依赖。"""
import math


def _text(value):
    if isinstance(value, bytes):
        value = value.decode('ascii', errors='replace')
    return str(value).strip().strip('\x00').upper()


def _degrees(values, ref, positive, negative, limit):
    if len(values) != 3:
        raise ValueError('GPS 度分秒数量错误')
    degrees, minutes, seconds = map(float, values)
    if not all(math.isfinite(v) for v in (degrees, minutes, seconds)):
        raise ValueError('GPS 包含非有限数值')
    if not (0 <= degrees <= limit and 0 <= minutes < 60 and 0 <= seconds < 60):
        raise ValueError('GPS 度分秒超出范围')
    number = degrees + minutes / 60 + seconds / 3600
    if number > limit:
        raise ValueError('GPS 坐标超出范围')
    ref = _text(ref)
    if ref not in (positive, negative):
        raise ValueError('GPS 缺少有效的南北纬或东西经标记')
    return -number if ref == negative else number


def extract_gps(exif):
    try:
        gps = exif.get_ifd(0x8825)
        if not gps:
            return {'status': 'missing', 'summary': '照片没有 GPS 信息，地点无法核验。'}
        latitude = _degrees(gps[2], gps[1], 'N', 'S', 90)
        longitude = _degrees(gps[4], gps[3], 'E', 'W', 180)
        datum = _text(gps.get(18, ''))
        is_wgs84 = datum.replace(' ', '').replace('-', '') == 'WGS84'
        return {
            'status': 'ok', 'latitude': latitude, 'longitude': longitude,
            'coordinate_system': 'WGS84' if is_wgs84 or not datum else datum,
            'coordinate_system_assumed': not bool(datum),
            'datum_raw': datum or None,
        }
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError, OSError, SyntaxError) as exc:
        return {'status': 'invalid', 'summary': f'照片 GPS 字段无效，地点无法核验：{exc}'}


def check_location(gps, req):
    result = {'status': 'unverifiable', 'distance_m': None,
              'tolerance_m': req.location_tolerance_m, 'photo_gps': gps,
              'accident_latitude': req.accident_latitude,
              'accident_longitude': req.accident_longitude,
              'accident_coordinate_system': req.accident_coordinate_system}
    if gps['status'] != 'ok':
        result['summary'] = gps['summary']
        return result
    if req.accident_latitude is None or req.accident_longitude is None:
        result['summary'] = '已读取照片 GPS；请补充事故经纬度以比较地点。'
        return result
    if req.accident_coordinate_system != 'WGS84' or gps['coordinate_system'] != 'WGS84':
        result['summary'] = '坐标系未明确或不同；第一版只比较 WGS84，不直接混用地图坐标。'
        return result
    lat1, lat2 = map(math.radians, (gps['latitude'], req.accident_latitude))
    dlat = lat2 - lat1
    dlon = math.radians(req.accident_longitude - gps['longitude'])
    h = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    distance = 6371008.8 * 2 * math.asin(math.sqrt(max(0, min(1, h))))
    far = distance > req.location_tolerance_m
    result.update(status='suspicious' if far else 'normal', distance_m=round(distance, 2))
    result['summary'] = (
        f'照片记录位置与事故位置相距约 {distance:.1f} 米，超过配置范围，请核实补拍、定位误差或照片来源。'
        if far else f'照片记录位置与事故位置相距约 {distance:.1f} 米，未超过配置范围。'
    )
    if gps.get('coordinate_system_assumed'):
        result['summary'] += '照片未声明坐标基准，本次按 WGS84 假定计算。'
    return result
