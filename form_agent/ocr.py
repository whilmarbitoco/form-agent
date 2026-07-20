from paddleocr import PaddleOCR


class OCRReader:
    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.ocr = PaddleOCR(use_angle_cls=False, lang=lang, use_gpu=use_gpu, show_log=False)

    def read(self, image):
        result = self.ocr.ocr(np.array(image), cls=False)
        lines = []
        if result and result[0]:
            for line in result[0]:
                text = line[1][0]
                bbox = line[0]
                lines.append({"text": text, "bbox": bbox})
        return lines
