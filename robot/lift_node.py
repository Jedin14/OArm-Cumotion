#!/usr/bin/env python3
"""THE LIFT (2026-12-08): the C6 lift's height laser and its servo, on the receiver (io) PC.

  the laser   a Meskernel LDK40 at the top of the lift's column, looking down at the carriage
              the arms ride on (serial, 19200 baud): small at the top (~0.08 m), large at the
              bottom (~1.07 m)
  the servo   a Moons drive, CANopen node 3 (500 kbit/s; on the bench a USB-CAN adapter run by
              slcand as can2), driven in profile velocity

    -> /c60000004/vertical_distance   sensor_msgs/Range, the laser's distance (m), 10 Hz -- the x
                                      robot/height_box.py moves the box under the arms by
                                      (gap = 152 - (x + 10) cm). Sent only while the laser reads:
                                      nothing for 3 s and height_box falls back to its default
    <- /lift/jog                      std_msgs/Float32, m/s: + up, - down, 0 stop. Keep sending
                                      (the web GUI's hold buttons: ~7 a second): no word for
                                      jog_timeout_s (0.5) stops the lift
    -> /lift/status                   std_msgs/String, JSON, 5 Hz: the laser (connected? the
                                      distance, the height), the servo (connected? enabled?),
                                      moving, at a limit, why it will not move

Moving: only with a fresh laser reading; never above top (distance_top_m + top_margin_m) or below
bottom (distance_bottom_m); slow (slow_speed_mps) within slow_zone_m of either; stopped if the
laser does not change while it should be moving (a stalled lift or a frozen laser) -- held
stopped until the jog is released. The servo is reset and enabled at the FIRST jog (~4 s), not
at start: launching this only reads the laser. On exit: velocity 0, the drive disabled.

Either device may be missing or unplugged at any time: the node keeps running, says which is
disconnected, and reconnects by itself.

    python3 robot/lift_node.py --ros-args -p serial_port:=/dev/ttyUSB0 -p can_interface:=can2
    (robot/io.launch.py starts it: lift:=off for none, lift_port:=..., lift_can:=...)

Calibration (cento-ros-master cento_bringup/config/c6/lift_params.yaml): distance_bottom_m 1.068,
distance_top_m 0.076, 4968309 encoder pulses over that travel, 10000 pulses a motor turn
(~2 mm of lift a turn). The drive's velocity is in encoder pulses a second.
"""
import json
import math
import struct
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Range
from std_msgs.msg import Float32, String

# -- the LDK40 (cento-ros-master meskernel_sdk) ----------------------------------------------
LDK_REQUEST = bytes([0xAA, 0x00, 0x00, 0x20, 0x00, 0x01, 0x00, 0x06, 0x27])   # one slow reading
LDK_START = 0xAA
LDK_REPLY_LEN = 13
LDK_NO_TARGET = 0xFFFFFFFF                 # out of range, or the return too weak
LDK_BAUD = 19200

# -- the Moons drive, CANopen (cento-ros-master moons_sdk) -----------------------------------
NMT_START, NMT_STOP, NMT_RESET = 0x01, 0x02, 0x81
SDO_W1, SDO_W2 = 0x2F, 0x2B
CW_FAULT_RESET, CW_SHUTDOWN, CW_ENABLE, CW_START_HOMING, CW_DISABLE = 0x80, 0x06, 0x0F, 0x1F, 0x00
MODE_PROFILE_VELOCITY, MODE_HOMING = 3, 6
HOMING_HERE = 35                           # homing method 35: the current position is zero


def parse_ldk(frame):
    """A 13-byte LDK40 reply -> (distance mm, signal), or None (bad start byte / checksum)."""
    if len(frame) != LDK_REPLY_LEN or frame[0] != LDK_START:
        return None
    if (sum(frame[1:-1]) & 0xFF) != frame[-1]:
        return None
    return struct.unpack('>I', frame[6:10])[0], struct.unpack('>H', frame[10:12])[0]


class LiftNode(Node):
    def __init__(self):
        super().__init__('lift_node')
        p = self.declare_parameter
        p('serial_port', '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0')
        p('can_interface', 'can2')
        p('node_id', 3)
        p('distance_topic', '/c60000004/vertical_distance')
        p('frame_id', 'c60000004_range')
        p('range_max_m', 1.52)             # as the stand-in (robot/vertical_distance_pub.py)
        p('distance_bottom_m', 1.068)
        p('distance_top_m', 0.076)
        p('encoder_pulses_travel', 4968309)
        p('top_margin_m', 0.010)
        p('bottom_margin_m', 0.0)
        p('max_speed_mps', 0.020)
        p('slow_speed_mps', 0.002)
        p('slow_zone_m', 0.030)
        p('jog_timeout_s', 0.5)
        p('stall_timeout_s', 1.5)
        p('laser_timeout_s', 1.0)          # no valid reading this long: the laser is not connected
        p('heartbeat_timeout_s', 3.0)      # the drive's heartbeat (1 s) missing this long: no servo
        g = lambda k: self.get_parameter(k).value
        self.port = str(g('serial_port'))
        self.iface = str(g('can_interface'))
        self.node_id = int(g('node_id'))
        self.bottom = float(g('distance_bottom_m'))
        self.top = float(g('distance_top_m'))
        if self.bottom <= self.top or int(g('encoder_pulses_travel')) <= 0:
            raise SystemExit('lift_node: distance_bottom_m must exceed distance_top_m, and '
                             'encoder_pulses_travel be > 0')
        self.m_per_pulse = (self.bottom - self.top) / float(g('encoder_pulses_travel'))
        self.up_limit = self.top + float(g('top_margin_m'))
        self.down_limit = self.bottom - float(g('bottom_margin_m'))
        self.max_speed = float(g('max_speed_mps'))
        self.slow_speed = min(float(g('slow_speed_mps')), self.max_speed)
        self.slow_zone = float(g('slow_zone_m'))
        self.jog_timeout = float(g('jog_timeout_s'))
        self.stall_timeout = float(g('stall_timeout_s'))
        self.laser_timeout = float(g('laser_timeout_s'))
        self.hb_timeout = float(g('heartbeat_timeout_s'))
        self.range_max = float(g('range_max_m'))
        self.frame_id = str(g('frame_id'))

        self.lock = threading.Lock()
        self.running = True
        # the laser
        self.ser = None
        self.laser_port_ok = False
        self.laser_error = ''
        self.distance = None               # m, last valid
        self.laser_t = 0.0                 # monotonic time of the last valid reading
        self.reply_t = 0.0                 # ... of the last well-formed reply (valid or not)
        self.no_target = False             # the last reply said: no target
        # the servo
        self.bus = None
        self.can_error = ''
        self.hb_t = 0.0
        self.nmt = None
        self.enabled = False
        self.enabling = False
        # the jog
        self.jog = 0.0                     # m/s asked for
        self.jog_t = 0.0
        self.moving = 0                    # -1 / 0 / +1 commanded now
        self.speed = 0.0                   # m/s commanded now
        self.limit = None                  # 'top' / 'bottom' while held there
        self.stalled = False
        self.note = ''
        self.progress_t = 0.0
        self.progress_d = None

        self.pub_range = self.create_publisher(Range, str(g('distance_topic')), 10)
        self.pub_status = self.create_publisher(
            String, '/lift/status', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Float32, '/lift/jog', self.on_jog, 10)
        self.create_timer(0.1, self.publish_range)
        self.create_timer(0.2, self.publish_status)
        self.threads = [threading.Thread(target=f, daemon=True)
                        for f in (self.laser_loop, self.can_loop, self.control_loop)]
        for t in self.threads:
            t.start()
        self.get_logger().info(
            f'laser {self.port}, servo node {self.node_id} on {self.iface}: '
            f'{g("distance_topic")} (Range, m), /lift/jog (Float32, m/s, + up), /lift/status. '
            f'Travel {self.up_limit:.3f}..{self.down_limit:.3f} m of laser distance')

    # -- the laser ------------------------------------------------------------------------

    def laser_loop(self):
        import serial
        warned = None
        while self.running:
            if self.ser is None:
                try:
                    self.ser = serial.Serial(self.port, LDK_BAUD, timeout=0.2)
                    self.ser.reset_input_buffer()
                    self.laser_port_ok, self.laser_error = True, ''
                    self.get_logger().info(f'laser: {self.port} open')
                    warned = None
                except (OSError, serial.SerialException) as e:
                    self.laser_port_ok, self.laser_error = False, str(e)
                    if warned != str(e):
                        warned = str(e)
                        self.get_logger().warning(f'laser: cannot open {self.port} ({e}); retrying')
                    time.sleep(2.0)
                    continue
            try:
                self.ser.write(LDK_REQUEST)
                frame = self.read_frame()
            except (OSError, serial.SerialException) as e:
                self.get_logger().warning(f'laser: {self.port} lost ({e}); reopening')
                try:
                    self.ser.close()
                except Exception:              # noqa: BLE001
                    pass
                self.ser = None
                self.laser_port_ok, self.laser_error = False, str(e)
                time.sleep(1.0)
                continue
            r = parse_ldk(frame) if frame else None
            if r is not None:
                mm, _signal = r
                now = time.monotonic()
                with self.lock:
                    self.reply_t = now
                    self.no_target = mm == LDK_NO_TARGET
                    if not self.no_target:
                        self.distance, self.laser_t = mm / 1000.0, now
            time.sleep(0.05)               # it settles about 20 readings a second

    def read_frame(self):
        """Up to the start byte (the module may have been mid-reply), then the rest."""
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            b = self.ser.read(1)
            if b and b[0] == LDK_START:
                rest = self.ser.read(LDK_REPLY_LEN - 1)
                return bytes([LDK_START]) + rest if len(rest) == LDK_REPLY_LEN - 1 else None
        return None

    def laser_now(self):
        """(fresh distance m or None, state): ok / no_target / no_reply / no_port."""
        now = time.monotonic()
        with self.lock:
            if not self.laser_port_ok:
                return None, 'no_port'
            if now - self.laser_t <= self.laser_timeout and self.distance is not None:
                return self.distance, 'ok'
            if now - self.reply_t <= self.laser_timeout and self.no_target:
                return None, 'no_target'
            return None, 'no_reply'

    # -- the servo ------------------------------------------------------------------------

    def can_loop(self):
        import can
        warned = None
        while self.running:
            if self.bus is None:
                try:
                    try:
                        self.bus = can.Bus(channel=self.iface, interface='socketcan')
                    except TypeError:                # python-can 3.x
                        self.bus = can.interface.Bus(channel=self.iface, bustype='socketcan')
                    self.can_error = ''
                    self.get_logger().info(f'servo: {self.iface} open')
                    warned = None
                except Exception as e:               # noqa: BLE001 - no such interface, down, ...
                    self.can_error = str(e) or type(e).__name__
                    if warned != self.can_error:
                        warned = self.can_error
                        self.get_logger().warning(f'servo: cannot open {self.iface} ({e}); retrying')
                    time.sleep(2.0)
                    continue
            try:
                msg = self.bus.recv(timeout=0.2)
            except Exception as e:                   # noqa: BLE001 - the interface went away
                self.get_logger().warning(f'servo: {self.iface} lost ({e}); reopening')
                self.close_bus()
                self.can_error = str(e)
                time.sleep(1.0)
                continue
            if msg is not None and not msg.is_error_frame and msg.arbitration_id == 0x700 + self.node_id:
                with self.lock:
                    self.hb_t = time.monotonic()
                    self.nmt = msg.data[0] if len(msg.data) else None

    def close_bus(self):
        bus, self.bus = self.bus, None
        with self.lock:
            self.enabled = False
        if bus is not None:
            try:
                bus.shutdown()
            except Exception:                        # noqa: BLE001
                pass

    def send(self, can_id, data):
        import can
        bus = self.bus
        if bus is None:
            return False
        try:
            bus.send(can.Message(arbitration_id=can_id, data=bytes(data), is_extended_id=False))
            return True
        except Exception as e:                       # noqa: BLE001 - shown in the status
            self.can_error = str(e)
            return False

    def nmt_cmd(self, cmd):
        return self.send(0x000, [cmd, self.node_id])

    def sdo(self, index, value, size):
        code = SDO_W1 if size == 1 else SDO_W2
        data = [code, index & 0xFF, index >> 8, 0x00] + list(value.to_bytes(size, 'little')) \
            + [0] * (4 - size)
        return self.send(0x600 + self.node_id, data)

    def velocity(self, pulses_per_s):
        """RPDO3: controlword (enable operation) + the target velocity, pulses a second."""
        v = max(-(1 << 31), min((1 << 31) - 1, int(round(pulses_per_s))))
        return self.send(0x400 + self.node_id, [CW_ENABLE, 0x00] + list(struct.pack('<i', v)))

    def servo_seen(self):
        with self.lock:
            return self.bus is not None and time.monotonic() - self.hb_t <= self.hb_timeout

    def enable(self):
        """The drive reset and enabled in profile velocity, as cento-ros-master's MSDServo
        (reset, start, fault reset, homing method 35 here, enable, profile velocity, 0)."""
        self.enabling = True
        self.get_logger().info('servo: resetting and enabling (~4 s)')
        try:
            self.nmt_cmd(NMT_RESET)
            time.sleep(2.5)
            steps = [lambda: self.nmt_cmd(NMT_START),
                     lambda: self.sdo(0x6040, CW_FAULT_RESET, 2),
                     lambda: self.sdo(0x6060, MODE_HOMING, 1),
                     lambda: self.sdo(0x6098, HOMING_HERE, 1),
                     lambda: self.sdo(0x6040, CW_SHUTDOWN, 2),
                     lambda: self.sdo(0x6040, CW_ENABLE, 2),
                     lambda: self.sdo(0x6040, CW_START_HOMING, 2),
                     lambda: self.sdo(0x6040, CW_ENABLE, 2),
                     lambda: self.velocity(0),
                     lambda: self.sdo(0x6060, MODE_PROFILE_VELOCITY, 1)]
            ok = True
            for step in steps:
                ok = step() and ok
                time.sleep(0.1)
            with self.lock:
                self.enabled = ok
                self.hb_t = time.monotonic()   # its heartbeat pauses through the reset
            self.get_logger().info('servo: enabled' if ok else f'servo: enabling failed ({self.can_error})')
        finally:
            self.enabling = False

    def disable(self):
        if self.bus is None:
            return
        self.velocity(0)
        self.sdo(0x6040, CW_DISABLE, 2)
        time.sleep(0.01)
        self.nmt_cmd(NMT_STOP)
        with self.lock:
            self.enabled = False

    # -- the jog --------------------------------------------------------------------------

    def on_jog(self, msg):
        v = float(msg.data)
        if not math.isfinite(v):
            v = 0.0
        with self.lock:
            self.jog, self.jog_t = v, time.monotonic()

    def control_loop(self):
        while self.running:
            time.sleep(0.05)
            now = time.monotonic()
            with self.lock:
                want = self.jog if now - self.jog_t <= self.jog_timeout else 0.0
            if want == 0.0:
                self.stalled = False           # released: a stall stop clears
            servo = self.servo_seen()
            if not servo:
                with self.lock:
                    self.enabled = False
            if want != 0.0 and servo and not self.enabled and not self.enabling:
                self.enable()
                continue
            d, laser = self.laser_now()
            direction = (want > 0) - (want < 0)
            note, limit = '', None
            if direction and not servo:
                note, direction = 'servo not connected', 0
            elif direction and laser != 'ok':
                note, direction = 'no laser reading: not moving', 0
            elif direction and not self.enabled:
                note, direction = 'servo not enabled', 0
            elif direction > 0 and d <= self.up_limit:
                note, limit, direction = 'at the top', 'top', 0
            elif direction < 0 and d >= self.down_limit:
                note, limit, direction = 'at the bottom', 'bottom', 0
            elif self.stalled:
                note, direction = 'stopped: the laser did not change while moving -- release and try again', 0
            # the stall / frozen-laser watchdog
            if direction == 0 or direction != self.moving:
                self.progress_t, self.progress_d = now, d
            elif d is not None and self.progress_d is not None and abs(d - self.progress_d) >= 0.001:
                self.progress_t, self.progress_d = now, d
            elif now - self.progress_t > self.stall_timeout:
                self.stalled = True
                self.get_logger().warning('stopped: the laser did not change while moving')
                note, direction = 'stopped: the laser did not change while moving -- release and try again', 0
            speed = min(abs(want), self.max_speed)
            if direction and d is not None:
                to_limit = d - self.up_limit if direction > 0 else self.down_limit - d
                if to_limit < self.slow_zone:
                    speed = min(speed, self.slow_speed)
            speed = speed if direction else 0.0
            if self.enabled:
                self.velocity(direction * speed / self.m_per_pulse)   # + is up
            self.moving, self.speed, self.note, self.limit = direction, speed, note, limit

    # -- out --------------------------------------------------------------------------------

    def publish_range(self):
        d, laser = self.laser_now()
        if laser != 'ok':
            return                          # height_box: no reading -> its default after 3 s
        m = Range()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame_id
        m.radiation_type = Range.INFRARED
        m.field_of_view = 0.005
        m.min_range, m.max_range = 0.0, self.range_max
        m.range = float(d) if d <= self.range_max else math.inf
        self.pub_range.publish(m)

    def publish_status(self):
        d, laser = self.laser_now()
        servo = self.servo_seen()
        with self.lock:
            age = None if self.laser_t == 0.0 else round(time.monotonic() - self.laser_t, 1)
            nmt = self.nmt
        self.pub_status.publish(String(data=json.dumps({
            'laser': {'state': laser, 'connected': laser == 'ok', 'port': self.port,
                      'error': self.laser_error if laser == 'no_port' else '',
                      'distance_m': None if d is None else round(d, 4),
                      'height_m': None if d is None else round(self.bottom - d, 4),
                      'age_s': age},
            'servo': {'connected': servo, 'can': self.iface, 'node': self.node_id,
                      'error': '' if self.bus is not None else self.can_error,
                      'enabled': self.enabled, 'enabling': self.enabling,
                      'nmt': None if nmt is None else f'0x{nmt:02X}'},
            'moving': self.moving, 'speed_mps': round(self.speed, 4), 'limit': self.limit,
            'note': self.note, 'travel_m': round(self.bottom - self.top, 4),
            'limits_m': [round(self.up_limit, 4), round(self.down_limit, 4)],
            'max_speed_mps': self.max_speed})))

    def shutdown(self):
        self.running = False
        for t in self.threads:
            t.join(1.0)
        try:
            if self.enabled or self.enabling:  # never touch a drive this node did not enable
                self.disable()
        finally:
            self.close_bus()
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:              # noqa: BLE001
                    pass


def main(args=None):
    rclpy.init(args=args)
    node = LiftNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
