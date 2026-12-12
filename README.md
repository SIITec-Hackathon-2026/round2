# SIITec Hackathon 2569 — Vision-Language AI for Smart Factory

รอบชิงชนะเลิศ On-site (12–13 ธ.ค. 2569): ชุดเครื่องมือ **กล้อง + Arduino + AI (OWLv2)** ใช้จาก notebook เดียว เตรียมเครื่องให้พร้อมก่อนวันงาน

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SIITec-Hackathon-2026/round2/blob/main/round2.ipynb)

เปิด `round2.ipynb` → กด ▶ ที่เซลล์เดียวของโน้ตบุ๊ก ได้หน้าจอแบบ editor เหมือนรอบคัดเลือก:
ซ้ายมีแท็บ **วิธีใช้** กับสองไฟล์ `prompts.txt` (สิ่งที่ให้ AI หา) และ `script.py` (`my_preprocess`, `my_filter`, `my_control`, `my_draw`) ·
ขวาคือภาพสดจากกล้อง (ดู **ต่อเนื่อง** หรือ **ถ่ายทีละภาพ**) หรือ**รูปตัวอย่าง 20 รูป** (ปุ่มรูปภาพ ไม่ต้องมีกล้อง · ไฟล์พิมพ์ A4 เลขตรงกัน: [`pictures/print_A4.pdf`](pictures/print_A4.pdf) พิมพ์แบบ Actual size) + แผงทดสอบ Arduino · ล่างคือผลและข้อผิดพลาด · กด **Run** หรือ Ctrl+Enter

คู่มือรอบชิงชนะเลิศ: [`manual_round2.pdf`](manual_round2.pdf) · ติดตั้งบนเครื่องตัวเอง (Windows · Mac): [`install_windows.pdf`](install_windows.pdf)

### ตรวจเครื่องก่อนวันงาน

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SIITec-Hackathon-2026/round2/blob/main/check.ipynb)

`check.ipynb` — รันทีละเซลล์ ทุกเซลล์ต้องขึ้น **ผ่าน** (กล้อง, Arduino, AI)

ใช้ได้ 2 แบบ **โค้ดเหมือนกันทุกบรรทัด**

| | Colab | เครื่องตัวเอง (แนะนำ ถ้าทำได้) |
|---|---|---|
| ติดตั้ง | ไม่ต้อง | ครั้งเดียว ก่อนวันงาน (ดูด้านล่าง) |
| กล้อง + Arduino | ภาพสดลื่น · AI กับ Arduino ราว 3–5 รอบ/วินาที (ผ่านเบราว์เซอร์ ขึ้นกับเน็ต) | ราว 30 รอบ/วินาที |
| AI (OWLv2) | GPU ของ Colab ถ้าได้ · ถ้าไม่ได้ GPU ช้ามาก (ราว 20 วินาที/ภาพ) | การ์ดจอ NVIDIA ราว 0.1 วินาที/ภาพ · ไม่มีการ์ดจอ หลายวินาที/ภาพ |

## เขียนเองใน notebook (ไม่ใช้หน้าจอ)

```python
from siitec_io import open_camera, open_arduino, load_owl, draw, Screen

cam = open_camera()                 # กล้อง
ard = open_arduino()                # Arduino (หาพอร์ตเอง)
owl = load_owl()                    # AI
screen = Screen()                   # แสดงภาพใน notebook

img = cam.read()                    # ภาพ numpy RGB (สูง x กว้าง x 3) · cam.read(320) = ภาพกว้าง 320 (เร็วขึ้น)
found = owl.detect(img, ["a human face", "a cup"])   # [{"label", "score", "box": [x1, y1, x2, y2]}]
print(ard.send("LED R 1"))          # ส่งคำสั่ง 1 บรรทัด ได้คำตอบ 1 บรรทัด
screen.show(draw(img, found))
```

## คำสั่ง Arduino (โปรแกรม `siitec_arduino/siitec_arduino.ino` บน Uno + Easy Module Shield)

| คำสั่ง | ทำอะไร | ตอบ |
|---|---|---|
| `PING` | ทดสอบ | `PONG` |
| `LED R 1` / `LED B 0` | ไฟแดง D12 / ไฟน้ำเงิน D13 | `OK ...` |
| `RGB r g b` | ไฟ RGB (0–255) | `OK ...` |
| `BUZZ ms` | เสียงบัซเซอร์ | `OK ...` |
| `SERVO องศา` | servo ขา D7 (0–180) | `OK ...` |
| `READ A0` | อ่านขาแอนะล็อก (A0 ปุ่มหมุน, A1 แสง, A2 อุณหภูมิ) | `A0 512` |
| `READ D2` | อ่านขาดิจิทัล (D2 D3 ปุ่มกด, D6 อินฟราเรด) | `D2 1` |

## ลงโปรแกรมให้ Arduino (ครั้งเดียวต่อบอร์ด)

1. ติดตั้ง [Arduino IDE](https://www.arduino.cc/en/software) แล้วเปิดไฟล์ `siitec_arduino/siitec_arduino.ino`
2. เสียบบอร์ด เลือก **Tools > Board > Arduino Uno** และ **Tools > Port** (พอร์ตของบอร์ด)
3. กด **Upload** (ลูกศรขวา) รอจนขึ้น Done uploading แล้ว**ปิด Arduino IDE** (ถ้าเปิดค้างไว้ notebook จะเปิดพอร์ตไม่ได้)
4. ตรวจด้วย `check.ipynb` หรือกดปุ่มไฟในแผงทดสอบ Arduino บนหน้าจอ

## แบบที่ 1: Colab

กดปุ่ม **Open in Colab** ด้านบน **ด้วย Chrome หรือ Edge** (Safari/Firefox ใช้พอร์ต USB ไม่ได้)

- ครั้งแรก Colab จะถามสิทธิ์ใช้กล้องและพอร์ต (Serial): กด **Accept** แล้ว **รันเซลล์นั้นใหม่**
- ครั้งแรกบนเครื่องนั้น กดปุ่ม **เชื่อมต่อ Arduino** (บนภาพ) หรือ **เลือกพอร์ต Arduino** (check.ipynb) แล้วเลือกบอร์ด ครั้งต่อไปไม่ต้องเลือก
- Arduino จะรีสตาร์ตทุกครั้งที่เริ่มเซลล์ใหม่ที่ใช้มัน (ราว 2 วินาที) ไม่ใช่ข้อผิดพลาด
- เลือก Runtime > Change runtime type > T4 GPU

## แบบที่ 2: เครื่องตัวเอง (Windows)

คู่มือมีภาพทีละขั้น: [`install_windows.pdf`](install_windows.pdf)

ทำให้เสร็จ **ก่อนวันงาน** ต้องดาวน์โหลดราว 1.5 GB (มีการ์ดจอ NVIDIA ราว 4 GB) Wi-Fi ในงานไม่พอ

1. ติดตั้ง **Python 3.12** จาก [python.org](https://www.python.org/downloads/windows/) ติ๊ก **Add python.exe to PATH** ตอนติดตั้ง
2. หน้านี้กด **Code > Download ZIP** แล้วแตกไฟล์ไว้ในโฟลเดอร์ที่ชื่อไม่มีภาษาไทยและไม่มีเว้นวรรค เช่น `C:\siitec`
3. ดับเบิลคลิก **`setup.bat`** รอจนขึ้น `[OK] Done`
4. ดับเบิลคลิก **`start.bat`** Jupyter จะเปิด `round2.ipynb` ในเบราว์เซอร์ กด ▶ · ตรวจเครื่องด้วย `check.ipynb` (เปิดจากแถบไฟล์ด้านซ้าย)

Mac: แนะนำ Colab ด้วย Chrome (ดูหน้า Mac ใน [`install_windows.pdf`](install_windows.pdf)) · ติดตั้งบนเครื่อง Mac / Linux: `python3 -m venv .venv && .venv/bin/pip install torch torchvision -r requirements.txt && .venv/bin/jupyter lab round2.ipynb`

## ถ้ามีปัญหา

| อาการ | ทำอย่างนี้ |
|---|---|
| ไม่เจอ Arduino | ใช้สาย USB ที่ส่งข้อมูลได้ (สายชาร์จอย่างเดียวใช้ไม่ได้) · บอร์ดชิป CH340 บน Windows อาจต้องลงไดรเวอร์ CH340 · ดูเลขพอร์ตใน Device Manager > Ports แล้วใส่เอง `open_arduino("COM3")` |
| เปิดพอร์ตไม่ได้ | ปิด Serial Monitor ของ Arduino IDE และ notebook อื่นที่เปิดพอร์ตค้าง หรือ `ard.close()` ตัวเก่า |
| ได้กล้องโน้ตบุ๊กแทนกล้อง USB (เช่น MacBook) | กดปุ่ม **สลับกล้อง**: Colab อยู่มุมขวาบนของภาพสด · เครื่องตัวเองอยู่บนแถบเหนือภาพ · จำกล้องที่เลือกไว้ใช้ครั้งต่อไป |
| เปิดกล้องไม่ได้ | ปิด Zoom / Teams / แอป Camera · กล้องตัวที่สองใช้ `open_camera(1)` |
| สายกล้องหรือ Arduino หลุด | เสียบกลับ หน้าจอต่อให้เองในไม่กี่วินาที (ไฟสถานะเหนือภาพกลับเป็นสีเขียว) ไม่ต้องรันเซลล์ใหม่ · มีกล้อง USB หน้าจอเลือกกล้อง USB ก่อนกล้องในเครื่อง |
| บอร์ดตอบ `ERR` หรือ `TIMEOUT` | ลงโปรแกรม `siitec_arduino.ino` ใหม่ · เช็กว่าคำสั่งสะกดถูก |
| AI ช้ามาก | ไม่มีการ์ดจอ NVIDIA: ใช้ `cam.read(320)` และไม่ต้องให้ AI ดูทุกรอบ หรือใช้ GPU ของ Colab |
| Colab: Permission denied / permissions policy | กด Accept ที่กล่องที่ Colab ถาม แล้วรันเซลล์ใหม่ |

## ที่มาและสัญญาอนุญาต

OWLv2 (`google/owlv2-base-patch16-ensemble`) © Google ใช้ภายใต้ Apache 2.0 · โหลดผ่าน Hugging Face `transformers` (Apache 2.0)

รูปตัวอย่างใน `pictures/`: ชุดข้อมูล VisA (Amazon, [spot-diff](https://github.com/amazon-science/spot-diff)) ใช้ภายใต้ CC BY 4.0 · ย่อขนาดและเปลี่ยนชื่อไฟล์
