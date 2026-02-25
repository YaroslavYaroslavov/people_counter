import cv2
from ultralytics import YOLO

# --- НАСТРОЙКИ ---
IP_CAMERA_URL = "http://192.168.1.2:8080/video"
CONFIDENCE_THRESHOLD = 0.5
STABLE_FRAMES = 5  # Сколько кадров человек должен быть виден, чтобы считать его реальным
DISAPPEAR_FRAMES = 3  # Сколько кадров человек может пропадать, прежде чем мы его "забудем"
# -----------------

class StablePeopleCounter:
    def __init__(self, stable_frames=5, disappear_frames=3):
        self.stable_frames = stable_frames
        self.disappear_frames = disappear_frames
        self.tracked_people = {}  # Словарь для отслеживания "стабильности" каждого человека
        self.stable_count = 0
    
    def update(self, boxes):
        current_people = set()
        
        # Получаем центры всех обнаруженных людей в текущем кадре
        for box in boxes:
            # Берем центр bounding box'а как уникальный идентификатор (упрощенно)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # Упрощенная идентификация: ищем ближайшего известного человека
            found = False
            for person_id, data in list(self.tracked_people.items()):
                prev_x, prev_y = data['position']
                # Если человек близко к предыдущей позиции - это тот же
                if abs(prev_x - center_x) < 50 and abs(prev_y - center_y) < 50:
                    data['frames_seen'] += 1
                    data['disappeared'] = 0
                    data['position'] = (center_x, center_y)
                    current_people.add(person_id)
                    found = True
                    break
            
            if not found:
                # Новый потенциальный человек
                new_id = len(self.tracked_people)
                self.tracked_people[new_id] = {
                    'position': (center_x, center_y),
                    'frames_seen': 1,
                    'disappeared': 0
                }
                current_people.add(new_id)
        
        # Обновляем счетчики для тех, кого не видели в этом кадре
        for person_id in list(self.tracked_people.keys()):
            if person_id not in current_people:
                self.tracked_people[person_id]['disappeared'] += 1
                # Если человек пропадал слишком долго - удаляем
                if self.tracked_people[person_id]['disappeared'] > self.disappear_frames:
                    del self.tracked_people[person_id]
        
        # Считаем только тех, кого видели достаточно кадров
        self.stable_count = sum(1 for p in self.tracked_people.values() 
                                if p['frames_seen'] >= self.stable_frames)
        return self.stable_count

def main():
    print("[INFO] Загружаю модель YOLOv8...")
    model = YOLO('yolov8m.pt')
    counter = StablePeopleCounter(stable_frames=5, disappear_frames=3)
    
    print(f"[INFO] Подключаюсь к камере: {IP_CAMERA_URL}")
    cap = cv2.VideoCapture(IP_CAMERA_URL)
    
    if not cap.isOpened():
        print("[ОШИБКА] Не удалось подключиться к камере.")
        return
    
    while True:
        success, frame = cap.read()
        if not success:
            continue
        
        results = model(frame, classes=0, verbose=False, conf=CONFIDENCE_THRESHOLD)
        
        raw_count = len(results[0].boxes)
        stable_count = counter.update(results[0].boxes)
        
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f'Raw: {raw_count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f'Stable: {stable_count}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Stable People Counter (Press Q to quit)', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()