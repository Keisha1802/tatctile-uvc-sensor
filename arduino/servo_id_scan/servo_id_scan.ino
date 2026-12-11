// servo_id_scan.ino — find and identify Waveshare/Feetech ST/SC bus servos (ST3215, STS...)
// Board: Waveshare "Servo Driver with ESP32" (servo bus on GPIO 18 = RX, 19 = TX, 1 Mbit/s).
// If your own sketch used other pins/baud for the servo bus, change S_RXD / S_TXD / BUS_BAUD.
// Library: SCServo (Waveshare/Feetech, "SCServo" in the Arduino library manager, or the zip
// from the Waveshare wiki).  Servos need the board's DC input (USB powers only the ESP32).
//
// Serial Monitor at 115200, line ending "Newline". Commands:
//   s            scan IDs 0..253 (also done at start)
//   w            watch: position/load of every servo found, 5x per second
//                (move or squeeze ONE finger by hand: the ID whose numbers change is that one)
//                any key stops it
//   g <id>       wiggle servo <id>: +-60 steps (~5 deg) and back
//   g all        wiggle each servo in turn
//   t <id> 0|1   torque off / on
//   i <old> <new>  give servo <old> the ID <new> (stored in the servo; refused if <new> is taken)
//   o <id>       show servo <id>'s encoder offset (position correction) and position
//   z <id> <shift>  SHIFT servo <id>'s encoder by <shift> steps (stored in the servo): its position
//                reading moves by <shift>, so the encoder end (0 / 4095) moves away from the pose.
//                Torque goes OFF first (nothing moves). Prints the NEW zero_offset for the lab sketch.
//   c <id>       CENTRE: servo <id>'s CURRENT position becomes encoder 2048 (the middle, stored in the
//   c all        servo), so the encoder end (0 / 4095) is half a turn away. Torque OFF first.
//                Prints the PC command that keeps every angle the same (servo_fw.py encshift-add).
// Nothing moves except with 'g'. Check nothing can be pinched before 'g'.
#include <SCServo.h>

#define S_RXD    18
#define S_TXD    19
#define BUS_BAUD 1000000
#define MAX_ID   253
#define WIGGLE   60

SMS_STS st;
int found[MAX_ID + 1];
int nFound = 0;

int busRx = S_RXD, busTx = S_TXD;
long busBaud = BUS_BAUD;

bool anyServo() {                         // quick: IDs 1..12
  for (int id = 1; id <= 12; id++) if (st.Ping(id) != -1) return true;
  return false;
}

void findBus() {                          // the lab sketch may use another baud / swapped pins
  long bauds[] = {1000000, 500000, 250000, 128000, 115200, 76800, 57600, 38400};
  int pins[2][2] = {{S_RXD, S_TXD}, {S_TXD, S_RXD}};
  for (int p = 0; p < 2; p++)
    for (int b = 0; b < 8; b++) {
      Serial1.end();
      Serial1.begin(bauds[b], SERIAL_8N1, pins[p][0], pins[p][1]);
      delay(30);
      if (anyServo()) {
        busRx = pins[p][0]; busTx = pins[p][1]; busBaud = bauds[b];
        Serial.printf("[BUS] servos answer at %ld baud, RX %d TX %d\n", busBaud, busRx, busTx);
        return;
      }
    }
  Serial1.end();
  Serial1.begin(BUS_BAUD, SERIAL_8N1, S_RXD, S_TXD);
  Serial.println("[BUS] no servo at any baud / pin order: DC power on? (USB alone does not power the servos)");
}

void scan() {
  nFound = 0;
  if (!anyServo()) findBus();
  Serial.println("[SCAN] IDs 0..253 ...");
  for (int id = 0; id <= MAX_ID; id++) {
    if (st.Ping(id) != -1) {
      found[nFound++] = id;
      int pos = st.ReadPos(id);
      int load = st.ReadLoad(id);
      int volt = st.ReadVoltage(id);
      int temp = st.ReadTemper(id);
      Serial.printf("  ID %3d: found   position %5d  load %+5d  %.1f V  %d C\n",
                    id, pos, load, volt / 10.0, temp);
    }
  }
  if (nFound == 0)
    Serial.println("[SCAN] no servo answered: DC power on? pins/baud right (S_RXD/S_TXD/BUS_BAUD)?");
  else
    Serial.printf("[SCAN] %d servo(s)\n", nFound);
}

void watch() {
  int ref[MAX_ID + 1];
  for (int i = 0; i < nFound; i++) ref[i] = st.ReadPos(found[i]);
  Serial.println("[WATCH] move ONE finger by hand; '<<' marks the one that moved. Any key = stop.");
  while (!Serial.available()) {
    for (int i = 0; i < nFound; i++) {
      int id = found[i];
      int pos = st.ReadPos(id), load = st.ReadLoad(id);
      int d = pos - ref[i];
      Serial.printf("ID%d: %5d (%+5d) load %+5d%s | ", id, pos, d, load,
                    (abs(d) > 15 || abs(load) > 80) ? " <<" : "");
    }
    Serial.println();
    delay(200);
  }
  while (Serial.available()) Serial.read();
}

void wiggle(int id) {
  int p0 = st.ReadPos(id);
  if (p0 < 0) { Serial.printf("  ID %d: no answer\n", id); return; }
  Serial.printf("  ID %d: wiggle around %d\n", id, p0);
  int targets[3] = {p0 + WIGGLE, p0 - WIGGLE, p0};
  for (int k = 0; k < 3; k++) {
    int t = constrain(targets[k], 0, 4095);
    st.WritePosEx(id, t, 600, 50);          // speed 600 steps/s, acceleration 50
    delay(400);
  }
  Serial.printf("  ID %d: back at %d\n", id, st.ReadPos(id));
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(BUS_BAUD, SERIAL_8N1, S_RXD, S_TXD);
  st.pSerial = &Serial1;
  delay(2000);                            // let the servos boot
  scan();
  Serial.println("commands: s | w | g <id> | g all | t <id> 0|1 | i <old> <new> | o <id> | z <id> <shift> | c <id> | c all");
}

void setId(int oldId, int newId) {
  if (newId < 0 || newId > 253) { Serial.println("[ID] IDs are 0..253"); return; }
  if (st.Ping(oldId) == -1) { Serial.printf("[ID] no servo answers as ID %d\n", oldId); return; }
  if (oldId != newId && st.Ping(newId) != -1) {
    Serial.printf("[ID] ID %d is already used: give that servo a free ID first (e.g. i %d 200)\n", newId, newId);
    return;
  }
  st.unLockEprom(oldId);
  st.writeByte(oldId, SMS_STS_ID, newId);
  delay(50);
  st.LockEprom(newId);
  Serial.printf("[ID] %d -> %d: %s\n", oldId, newId, st.Ping(newId) != -1 ? "OK" : "FAILED");
  scan();
}

#define OFS_ADDR 31          // SMS_STS_OFS_L: position correction, bit 11 = sign, +-2047 steps

int readOfs(int id) {
  int v = st.readWord(id, OFS_ADDR);
  if (v < 0) return -99999;
  return (v & 0x800) ? -(v & 0x7FF) : (v & 0x7FF);
}

bool writeOfs(int id, int ofs) {
  if (ofs > 2047 || ofs < -2047) return false;
  int v = ofs < 0 ? ((-ofs) | 0x800) : ofs;
  st.unLockEprom(id);
  int r = st.writeWord(id, OFS_ADDR, v);
  delay(50);
  st.LockEprom(id);
  delay(50);
  return r != -1;
}

int wrapDiff(int a, int b) {            // a - b on the 0..4095 circle, -2048..2047
  int d = (a - b) % 4096;
  if (d > 2047) d -= 4096;
  if (d < -2048) d += 4096;
  return d;
}

void showOfs(int id) {
  if (st.Ping(id) == -1) { Serial.printf("[OFS] no servo answers as ID %d\n", id); return; }
  Serial.printf("[OFS] ID %d: offset %d  position %d\n", id, readOfs(id), st.ReadPos(id));
}

void shiftEncoder(int id, int shift) {
  if (st.Ping(id) == -1) { Serial.printf("[OFS] no servo answers as ID %d\n", id); return; }
  st.EnableTorque(id, 0);                 // a new reading with torque on would make it move
  delay(100);
  int o0 = readOfs(id), p0 = st.ReadPos(id);
  if (o0 == -99999 || p0 < 0) { Serial.println("[OFS] read failed"); return; }
  Serial.printf("[OFS] ID %d torque OFF. before: offset %d  position %d\n", id, o0, p0);
  // the sign convention of the offset is not the same in every firmware: try one, check, else the other
  int tries[2] = {o0 - shift, o0 + shift};
  for (int k = 0; k < 2; k++) {
    if (!writeOfs(id, tries[k])) { Serial.printf("[OFS] offset %d out of range (+-2047)\n", tries[k]); continue; }
    delay(100);
    int p1 = st.ReadPos(id), d = wrapDiff(p1, p0);
    Serial.printf("[OFS] offset %d -> position %d (moved %+d)\n", tries[k], p1, d);
    if (abs(d - shift) < 30) {
      Serial.printf("[OFS] DONE. reading shifted by %+d steps.\n", d);
      Serial.printf("[OFS] in the lab sketch: zero_offset of this servo = old value %+d  (e.g. 1343 -> %d)\n",
                    d, (1343 + d + 4096) % 4096);
      Serial.println("[OFS] torque stays OFF until the lab sketch runs again.");
      return;
    }
  }
  writeOfs(id, o0);
  Serial.printf("[OFS] could not shift as asked: offset put back to %d, position %d\n", o0, st.ReadPos(id));
}

void centre(int id) {
  if (st.Ping(id) == -1) { Serial.printf("[CTR] no servo answers as ID %d\n", id); return; }
  st.EnableTorque(id, 0);
  delay(100);
  int p0 = st.ReadPos(id), o0 = readOfs(id);
  st.unLockEprom(id);
  st.CalibrationOfs(id);                  // current position -> 2048
  delay(100);
  st.LockEprom(id);
  delay(100);
  int p1 = st.ReadPos(id), d = wrapDiff(p1, p0);
  Serial.printf("[CTR] ID %d: position %d -> %d (offset %d -> %d), shifted %+d\n", id, p0, p1, o0, readOfs(id), d);
  if (abs(p1 - 2048) > 30) Serial.printf("[CTR] ID %d: NOT at 2048 - centring failed, nothing to change on the PC\n", id);
  else Serial.printf("RUN:  ./run.sh --script=servo_fw.py encshift-add %d %d\n", id, d);
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line == "s") scan();
  else if (line == "w") watch();
  else if (line == "g all") { for (int i = 0; i < nFound; i++) { wiggle(found[i]); delay(2000); } }
  else if (line.startsWith("g ")) wiggle(line.substring(2).toInt());
  else if (line.startsWith("t ")) {
    int sp = line.indexOf(' ', 2);
    int id = line.substring(2, sp).toInt(), on = line.substring(sp + 1).toInt();
    st.EnableTorque(id, on);
    Serial.printf("  ID %d torque %s\n", id, on ? "ON" : "OFF");
  }
  else if (line.startsWith("i ")) {
    int sp = line.indexOf(' ', 2);
    if (sp > 0) setId(line.substring(2, sp).toInt(), line.substring(sp + 1).toInt());
    else Serial.println("usage: i <old> <new>");
  }
  else if (line.startsWith("o ")) showOfs(line.substring(2).toInt());
  else if (line == "c all") { for (int i = 0; i < nFound; i++) centre(found[i]);
                              Serial.println("[CTR] torque stays OFF until the lab sketch runs again."); }
  else if (line.startsWith("c ")) centre(line.substring(2).toInt());
  else if (line.startsWith("z ")) {
    int sp = line.indexOf(' ', 2);
    if (sp > 0) shiftEncoder(line.substring(2, sp).toInt(), line.substring(sp + 1).toInt());
    else Serial.println("usage: z <id> <shift steps>");
  }
  else if (line.length())
    Serial.println("commands: s | w | g <id> | g all | t <id> 0|1 | i <old> <new> | o <id> | z <id> <shift> | c <id> | c all");
}
