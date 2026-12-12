"""Charts and OpenCV heatmaps, carried over from the original app.

The heatmap functions are the original ones, unchanged. They are image-
processing visualisations (a blurred face box, Shi-Tomasi corners, a
Laplacian edge map); they do not show what any model looked at. The API
labels them that way.

Changes from the original, all documented:
* face boxes come from deepguard2.face (ResNet-10 SSD, else the original Haar
  cascade), so tracing still works where OpenCV lacks the Haar file;
* generate_face_heatmap guards against a constant heatmap (division by zero);
* figures are always closed (the original donut chart leaked one per request).
"""
import base64
import io

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import face as facemod  # noqa: E402


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def create_donut_chart(is_deepfake, confidence, title='Confidence in Image Classification'):
    fig, ax = plt.subplots(figsize=(6, 6))
    sizes = [confidence * 100, (1 - confidence) * 100]
    labels = ['Fake', 'Real'] if is_deepfake else ['Real', 'Fake']
    colors = ['#E0B0FF', '#6a0dad'] if is_deepfake else ['#6a0dad', '#E0B0FF']
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, pctdistance=0.85)
    ax.add_artist(plt.Circle((0, 0), 0.70, fc='white'))
    ax.set_title(title)
    return _fig_to_b64(fig)


def create_bar_chart(metrics, title='Quantitative Metrics'):
    if not metrics:
        return None
    fig, ax = plt.subplots(figsize=(12, 6))
    categories, values = list(metrics.keys()), list(metrics.values())
    ax.bar(range(len(categories)), values, align='center', alpha=0.8, color='#6a0dad')
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=16)
    ax.set_ylabel('Score', fontsize=12)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    fig.tight_layout()
    return _fig_to_b64(fig)


def create_radar_chart(scores, title='Key Indicators'):
    if not scores or len(scores) < 3:
        return None
    categories, values = list(scores.keys()), list(scores.values())
    n = len(categories)
    angles = [i / float(n) * 2 * np.pi for i in range(n)]
    values = values + values[:1]
    angles = angles + angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection='polar'))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.plot(angles, values, 'o-', linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    return _fig_to_b64(fig)


# ------------------------------------------------------------ original heatmaps
def generate_face_heatmap(image, face):
    heatmap = np.zeros(image.shape[:2], dtype=np.float32)
    (x, y, w, h) = face
    cv2.rectangle(heatmap, (x, y), (x + w, y + h), 1, -1)
    heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.7, heatmap, 0.3, 0)


def generate_landmark_heatmap(image, gray, face):
    (x, y, w, h) = face
    heatmap = np.zeros(image.shape[:2], dtype=np.float32)
    corners = cv2.goodFeaturesToTrack(gray[y:y + h, x:x + w], 25, 0.01, 10)
    if corners is not None:
        for corner in np.round(corners).astype(int):
            cx, cy = corner.ravel()
            cv2.circle(heatmap, (int(x + cx), int(y + cy)), 5, 1, -1)
    heatmap = cv2.GaussianBlur(heatmap, (31, 31), 0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.7, heatmap, 0.3, 0)


def generate_attention_heatmap(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    heatmap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.7, heatmap, 0.3, 0)


def cv2_to_base64(image):
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def detect_and_trace_face(image_bgr):
    """Original outputs: traced image and three heatmaps (base64), or four Nones when no face is found."""
    image = image_bgr.copy()
    faces = facemod.detect_faces(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not faces:
        return None, None, None, None
    (x, y, w, h) = faces[0]['box']
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_heatmap = generate_face_heatmap(image, (x, y, w, h))
    landmark_heatmap = generate_landmark_heatmap(image, gray, (x, y, w, h))
    attention_heatmap = generate_attention_heatmap(image)
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return (cv2_to_base64(image), cv2_to_base64(face_heatmap),
            cv2_to_base64(landmark_heatmap), cv2_to_base64(attention_heatmap))
