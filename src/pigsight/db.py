"""DB接続とカメラキャリブレーション情報の取得。"""

import logging
import psycopg2
from sshtunnel import SSHTunnelForwarder

logging.getLogger('sshtunnel').setLevel(logging.CRITICAL)

FARMS = {
    '100.103.254.119': 'arc',
    '100.98.180.73': 'sond',
}

SSH_USER = 'ecopork-user'
SSH_PASS = '1129'
DB_NAME = 'pds_type_b'
DB_USER = 'pds_b'
DB_PASS = '2w4f8qTUxXWQzsh'

INT_COLS = {
    "camera_id", "top_left_x", "top_left_y", "top_right_x", "top_right_y",
    "bottom_left_x", "bottom_left_y", "bottom_right_x", "bottom_right_y",
    "top_edge_distance_mm", "left_edge_distance_mm",
    "area_margin_mm", "t_margin_mm", "b_margin_mm", "l_margin_mm", "r_margin_mm",
    "channel",
}


def _connect(ssh_host):
    """SSHトンネル経由でDBに接続するコンテキストマネージャを返す。"""
    return SSHTunnelForwarder(
        (ssh_host, 22),
        ssh_username=SSH_USER,
        ssh_password=SSH_PASS,
        allow_agent=False,
        host_pkey_directories=[],
        remote_bind_address=('localhost', 5432)
    )


def _convert_value(col, val):
    if val is None:
        return val
    if col in INT_COLS:
        return int(val)
    if hasattr(val, 'as_integer_ratio'):
        return float(val)
    return val


def _query(ssh_host, sql):
    """SSHトンネル経由でSQLを実行し、dict のリストで返す。"""
    with _connect(ssh_host) as tunnel:
        conn = psycopg2.connect(
            host='localhost',
            port=tunnel.local_bind_port,
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASS,
        )
        cur = conn.cursor()
        cur.execute(sql)
        cols = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        cur.close()
        conn.close()

    return [
        {col: _convert_value(col, val) for col, val in zip(cols, row)}
        for row in rows
    ]


def fetch_cameras(ssh_host):
    """pose推定に必要なカメラ情報を取得する。"""
    return _query(ssh_host, """
        SELECT
            c.id AS camera_id,
            c.name AS camera_name,
            c.nvr_ip, c.channel,
            cc.rotation_degree,
            cc.top_left_x, cc.top_left_y,
            cc.top_right_x, cc.top_right_y,
            cc.bottom_left_x, cc.bottom_left_y,
            cc.bottom_right_x, cc.bottom_right_y,
            cc.target_fov_deg, cc.fisheye_fov_deg,
            cc.zoom, cc.radius_scale,
            cc.center_shift_x, cc.center_shift_y,
            cc.edge_alpha, cc.k1, cc.k2,
            cc.top_edge_distance_mm, cc.left_edge_distance_mm
        FROM cameras c
        JOIN camera_calibrations cc ON cc.camera_id = c.id
        ORDER BY c.id;
    """)


def fetch_calibrations(ssh_host):
    """全キャリブレーション情報（マージン含む）を取得する。"""
    return _query(ssh_host, """
        SELECT
            c.id AS camera_id,
            c.name AS camera_name,
            c.nvr_ip, c.channel,
            cc.rotation_degree,
            cc.top_left_x, cc.top_left_y,
            cc.top_right_x, cc.top_right_y,
            cc.bottom_left_x, cc.bottom_left_y,
            cc.bottom_right_x, cc.bottom_right_y,
            cc.target_fov_deg, cc.fisheye_fov_deg,
            cc.zoom, cc.radius_scale,
            cc.center_shift_x, cc.center_shift_y,
            cc.edge_alpha, cc.k1, cc.k2,
            cc.top_edge_distance_mm, cc.left_edge_distance_mm,
            cc.area_margin_mm, cc.t_margin_mm, cc.b_margin_mm,
            cc.l_margin_mm, cc.r_margin_mm
        FROM cameras c
        JOIN camera_calibrations cc ON cc.camera_id = c.id
        ORDER BY c.id;
    """)
