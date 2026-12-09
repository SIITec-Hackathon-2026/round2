// SIITec Hackathon 2569, round 2: Arduino Uno + Easy Module Shield V1, driven from Python (siitec_io.py).
// One command per line at 9600 baud; every command gets exactly one reply line.
//   PING              -> PONG
//   LED B 1 / LED R 0 blue LED D13, red LED D12          -> OK ...
//   RGB r g b         RGB LED D9 D10 D11, 0-255 each     -> OK ...
//   BUZZ ms           buzzer D5, 2 kHz, 1-2000 ms         -> OK ...
//   SERVO deg         servo on D7, 0-180                  -> OK ...
//   READ A0           analog pin 0-5 -> "A0 512" (A0 knob, A1 light, A2 LM35 temperature)
//   READ D2           digital pin 2-13 -> "D2 1" (D2 D3 buttons, D6 infrared)
//   anything else     -> ERR <command>
// Needs the Servo library (Arduino IDE: Sketch > Include Library > Manage Libraries > Servo).
#include <Servo.h>
Servo servo;
String line;

void reply(const String &s) { Serial.println(s); }

void handle(String c) {
  c.trim();
  c.toUpperCase();
  if (c == "PING") return reply("PONG");
  int a, b, g;
  if (c.startsWith("LED ") && c.length() >= 7) {
    char w = c.charAt(4); int v = c.substring(6).toInt();
    if (w == 'B') digitalWrite(13, v ? HIGH : LOW); else if (w == 'R') digitalWrite(12, v ? HIGH : LOW);
    else return reply("ERR " + c);
    return reply("OK " + c);
  }
  if (sscanf(c.c_str(), "RGB %d %d %d", &a, &g, &b) == 3) {
    analogWrite(9, constrain(a, 0, 255)); analogWrite(10, constrain(g, 0, 255)); analogWrite(11, constrain(b, 0, 255));
    return reply("OK " + c);
  }
  if (sscanf(c.c_str(), "BUZZ %d", &a) == 1) { tone(5, 2000, constrain(a, 1, 2000)); return reply("OK " + c); }
  if (sscanf(c.c_str(), "SERVO %d", &a) == 1) { servo.write(constrain(a, 0, 180)); return reply("OK " + c); }
  if (c.startsWith("READ A") && c.length() == 7) {
    int p = c.charAt(6) - '0';
    if (p < 0 || p > 5) return reply("ERR " + c);
    return reply("A" + String(p) + " " + String(analogRead(A0 + p)));
  }
  if (c.startsWith("READ D")) {
    int p = c.substring(6).toInt();
    if (p < 2 || p > 13) return reply("ERR " + c);
    return reply("D" + String(p) + " " + String(digitalRead(p)));
  }
  reply("ERR " + c);
}

void setup() {
  Serial.begin(9600);
  pinMode(13, OUTPUT); pinMode(12, OUTPUT);
  pinMode(2, INPUT); pinMode(3, INPUT); pinMode(6, INPUT);
  servo.attach(7);
  servo.write(90);
  reply("READY");
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { handle(line); line = ""; }
    else if (ch != '\r' && line.length() < 40) line += ch;
  }
}
