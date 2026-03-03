"""Generate QUASAR Implementation Summary PDF."""
from fpdf import FPDF
import os


class QuasarPDF(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, 'QUASAR - Implementation Summary', align='C')
        self.ln(4)
        self.set_draw_color(0, 102, 204)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(0, 70, 150)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(0, 102, 204)
        self.set_line_width(0.3)
        self.line(10, self.get_y(), 120, self.get_y())
        self.ln(4)

    def subsection_title(self, title):
        self.set_font('Helvetica', 'B', 11)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def body_text(self, text):
        self.set_font('Helvetica', '', 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def bullet(self, text, indent=15):
        x = self.get_x()
        self.set_font('Helvetica', '', 10)
        self.set_text_color(30, 30, 30)
        self.set_x(x + indent)
        self.multi_cell(0, 5.5, f"-  {text}")
        self.ln(1)

    def code_block(self, text):
        self.set_font('Courier', '', 9)
        self.set_fill_color(240, 240, 240)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5, text, fill=True)
        self.ln(3)

    def table_row(self, col1, col2, col3="", bold=False):
        style = 'B' if bold else ''
        self.set_font('Helvetica', style, 9)
        if bold:
            self.set_fill_color(0, 70, 150)
            self.set_text_color(255, 255, 255)
        else:
            self.set_fill_color(245, 245, 245)
            self.set_text_color(30, 30, 30)
        if col3:
            self.cell(70, 7, col1, border=1, fill=True)
            self.cell(60, 7, col2, border=1, fill=True)
            self.cell(50, 7, col3, border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        else:
            self.cell(90, 7, col1, border=1, fill=True)
            self.cell(90, 7, col2, border=1, fill=True, new_x="LMARGIN", new_y="NEXT")


def generate_pdf():
    pdf = QuasarPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ───────────────────── TITLE PAGE ─────────────────────
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font('Helvetica', 'B', 28)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 15, 'QUASAR', align='C', new_x="LMARGIN", new_y="NEXT")

    pdf.set_font('Helvetica', '', 14)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, 'Quantum-Inspired Adaptive Segmentation', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, 'for Aerial & Real-time Video', align='C', new_x="LMARGIN", new_y="NEXT")

    pdf.ln(10)
    pdf.set_draw_color(0, 102, 204)
    pdf.set_line_width(1)
    pdf.line(60, pdf.get_y(), 150, pdf.get_y())
    pdf.ln(10)

    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 8, 'Implementation Summary Report', align='C', new_x="LMARGIN", new_y="NEXT")

    pdf.ln(10)
    pdf.set_font('Helvetica', '', 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 7, 'Date: February 2026', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, 'Language: Python 3.14', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, 'Total Codebase: 2,991 Lines | 12 Python Files', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, 'Dataset: 57 Aerial Video Clips (VisDrone)', align='C', new_x="LMARGIN", new_y="NEXT")

    # ───────────────────── 1. PROJECT OVERVIEW ─────────────────────
    pdf.add_page()
    pdf.section_title('1. Project Overview')

    pdf.body_text(
        'QUASAR (Quantum-Inspired Adaptive Segmentation for Aerial & Real-time video) is a '
        'video segmentation framework designed to process aerial/drone footage and traffic '
        'surveillance videos. It performs unsupervised semantic segmentation without requiring '
        'pre-trained deep learning models or labeled training data.'
    )

    pdf.body_text(
        'The system segments each video frame into distinct semantic regions (roads, vegetation, '
        'buildings, vehicles, etc.) using a pipeline of classical computer vision algorithms '
        'combined with graph-based segmentation and clustering techniques.'
    )

    pdf.subsection_title('Key Capabilities')
    pdf.bullet('Unsupervised video segmentation (no training data required)')
    pdf.bullet('Graph-based segmentation using Felzenszwalb algorithm')
    pdf.bullet('Spatially-aware K-Means clustering for semantic grouping')
    pdf.bullet('Temporal consistency enforcement across video frames')
    pdf.bullet('Resolution-adaptive parameter scaling')
    pdf.bullet('Batch processing of large video datasets')
    pdf.bullet('Side-by-side output visualization (original vs segmented)')

    # ───────────────────── 2. ARCHITECTURE ─────────────────────
    pdf.add_page()
    pdf.section_title('2. System Architecture')

    pdf.body_text(
        'QUASAR follows a modular pipeline architecture. Each video frame passes through '
        'four stages: Preprocessing, Segmentation, Temporal Consistency, and Post-processing. '
        'The modules/ package contains 8 specialized Python modules.'
    )

    pdf.subsection_title('Processing Pipeline')
    pdf.code_block(
        'Input Video Frame\n'
        '       |\n'
        '       v\n'
        '[1] Preprocessing (bilateral filter, noise removal)\n'
        '       |\n'
        '       v\n'
        '[2] Segmentation (Felzenszwalb + K-Means clustering)\n'
        '       |\n'
        '       v\n'
        '[3] Temporal Consistency (exponential smoothing)\n'
        '       |\n'
        '       v\n'
        '[4] Post-processing (morphology, small region removal)\n'
        '       |\n'
        '       v\n'
        'Colored Segmentation Mask + Side-by-Side Output'
    )

    pdf.subsection_title('Module Structure')
    pdf.table_row('File', 'Lines', 'Purpose', bold=True)
    pdf.table_row('modules/segmentation.py', '299', 'Core segmentation algorithms')
    pdf.table_row('modules/temporal.py', '323', 'Temporal consistency enforcement')
    pdf.table_row('modules/postprocessing.py', '305', 'DBSCAN, morphology, refinement')
    pdf.table_row('modules/preprocessing.py', '225', 'Frame preprocessing & filtering')
    pdf.table_row('modules/ciwp_pso.py', '420', 'Particle Swarm Optimization')
    pdf.table_row('modules/annealing.py', '322', 'Simulated Annealing optimizer')
    pdf.table_row('modules/evaluation.py', '324', 'Segmentation quality metrics')
    pdf.table_row('modules/video_utils.py', '253', 'Video I/O utilities')
    pdf.ln(3)
    pdf.table_row('File', 'Lines', 'Purpose', bold=True)
    pdf.table_row('main.py', '261', 'Main CLI entry point')
    pdf.table_row('batch_fast.py', '183', 'Fast batch processor (480px)')
    pdf.table_row('generate_sample.py', '61', 'Synthetic test video generator')
    pdf.table_row('run_preview.py', '15', 'Quick preview script')

    # ───────────────────── 3. SEGMENTATION ALGORITHM ─────────────────────
    pdf.add_page()
    pdf.section_title('3. Core Segmentation Algorithm')

    pdf.body_text(
        'The primary segmentation algorithm implemented in graph_segmentation() combines '
        'three techniques for balanced visibility of both small objects (cars) and large '
        'regions (roads, vegetation):'
    )

    pdf.subsection_title('Step 1: Bilateral Filtering')
    pdf.body_text(
        'A bilateral filter (d=9, sigmaColor=50, sigmaSpace=50) is applied to remove '
        'noise while preserving edges. This is critical for aerial imagery where texture '
        'noise in roads and grass can cause over-segmentation.'
    )

    pdf.subsection_title('Step 2: Felzenszwalb Graph-Based Segmentation')
    pdf.body_text(
        'The Felzenszwalb algorithm from scikit-image creates an initial over-segmentation '
        'by building a graph where pixels are nodes and edges represent color differences. '
        'Parameters: scale=35 (controls segment size), sigma=0.5 (Gaussian smoothing), '
        'min_size=20 (minimum component size).'
    )

    pdf.subsection_title('Step 3: Spatially-Aware K-Means Clustering')
    pdf.body_text(
        'The over-segmented regions are clustered into n_clusters=15 semantic classes using '
        'K-Means. For each segment, a 5D feature vector is computed: [L, a, b, x, y] where '
        'L/a/b are mean LAB color values and x/y are normalized centroid coordinates with '
        'spatial_weight=0.05. This ensures nearby similar segments merge while distant ones '
        'remain separate.'
    )

    pdf.subsection_title('Resolution-Adaptive Scaling')
    pdf.body_text(
        'Parameters automatically adapt to input resolution. A reference width of 1360px '
        '(VisDrone standard) is used as baseline. For lower-resolution videos, scale and '
        'min_size are proportionally reduced to maintain consistent segmentation quality.'
    )
    pdf.code_block(
        'scale_factor = video_width / 1360.0\n'
        'scale_factor = clamp(scale_factor, 0.3, 1.5)\n'
        'adapted_scale = 35.0 * scale_factor\n'
        'adapted_min_size = int(20 * scale_factor)'
    )

    # ───────────────────── 4. TEMPORAL CONSISTENCY ─────────────────────
    pdf.add_page()
    pdf.section_title('4. Temporal Consistency')

    pdf.body_text(
        'The TemporalConsistencyEnforcer class in temporal.py ensures smooth segmentation '
        'transitions across video frames, preventing flickering and abrupt label changes.'
    )

    pdf.subsection_title('Mathematical Foundation')
    pdf.body_text('Temporal Penalty: P_temporal = Sum ||S_t - S_{t-1}||^2 / N')
    pdf.body_text("Exponential Smoothing: S'_t = alpha * S_t + (1 - alpha) * S_{t-1}")
    pdf.body_text('where alpha = 0.7 (70% current frame, 30% history)')

    pdf.subsection_title('Processing Logic')
    pdf.bullet('Frame difference < 10%: No correction needed (stable)')
    pdf.bullet('Frame difference 10-30%: Temporal window voting (moderate change)')
    pdf.bullet('Frame difference > 30%: Exponential smoothing (large change)')
    pdf.bullet('Size mismatch: Reset history (new video/resolution)')

    pdf.subsection_title('Temporal Window Voting')
    pdf.body_text(
        'When moderate changes are detected, weighted voting from up to 3 previous frames '
        'is used. Weights decay exponentially: current(1.0), t-1(0.5), t-2(0.25). This '
        'prevents a single noisy frame from disrupting the segmentation.'
    )

    # ───────────────────── 5. BATCH PROCESSING ─────────────────────
    pdf.add_page()
    pdf.section_title('5. Batch Processing Optimization')

    pdf.body_text(
        'The batch_fast.py script was developed to process the full 57-clip aerial dataset '
        'efficiently. The key optimization is downscaling frames before segmentation.'
    )

    pdf.subsection_title('Performance Comparison')
    pdf.table_row('Metric', 'Original (main.py)', 'Optimized (batch_fast.py)', bold=True)
    pdf.table_row('Processing Resolution', '1280x720 (original)', '480px width (downscaled)')
    pdf.table_row('Time per Clip', '~4 hours', '~2 minutes')
    pdf.table_row('Total for 57 Clips', '~9.5 days', '~2 hours')
    pdf.table_row('Speedup', '1x', '~120x')
    pdf.table_row('Output Quality', 'Full resolution', 'Near-identical (upscaled masks)')

    pdf.ln(3)
    pdf.subsection_title('Optimization Strategy')
    pdf.body_text(
        '1. Downscale each frame to 480px width (7x fewer pixels)\n'
        '2. Run segmentation on the small frame\n'
        '3. Apply temporal consistency on small label map\n'
        '4. Create colored mask at small size\n'
        '5. Upscale mask to original resolution using nearest-neighbor interpolation\n'
        '6. Combine with original frame for side-by-side comparison'
    )

    pdf.subsection_title('Resume Capability')
    pdf.body_text(
        'The script scans the output directory for existing *_seg.mp4 files and skips '
        'already-processed clips. This allows safe interruption and resumption.'
    )

    # ───────────────────── 6. DATASET ─────────────────────
    pdf.add_page()
    pdf.section_title('6. Dataset & Results')

    pdf.subsection_title('Input Dataset')
    pdf.table_row('Property', 'Value', bold=True)
    pdf.table_row('Source', 'North-East.mp4 (VisDrone-style aerial)')
    pdf.table_row('Location', 'datasets/Aerial_Small/')
    pdf.table_row('Total Clips', '57')
    pdf.table_row('Duration per Clip', '~3 seconds')
    pdf.table_row('Resolution', '1280x720 @ 30fps')
    pdf.table_row('Content', 'Aerial/drone view of urban traffic')

    pdf.ln(5)
    pdf.subsection_title('Output Results')
    pdf.table_row('Property', 'Value', bold=True)
    pdf.table_row('Output Location', 'output/vis_drone_results/')
    pdf.table_row('Files Generated', '57 (all clips processed)')
    pdf.table_row('Total Size', '1.6 GB')
    pdf.table_row('Format', 'Side-by-side MP4 (original | segmented)')
    pdf.table_row('Resolution', '2560x720 (doubled width)')
    pdf.table_row('Color Palette', '15 distinct semantic colors')
    pdf.table_row('Processing Time', '~2 hours total')

    pdf.ln(5)
    pdf.subsection_title('Color Palette (15 Classes)')
    colors_info = [
        'Forest Green - Vegetation/Trees',
        'Dark Gray - Roads/Asphalt',
        'Light Gray - Buildings/Rooftops',
        'Blue - Water features',
        'Beige - Bare ground/Sidewalks',
        'Red/Brown - Vehicles/Cars',
        'White - Road markings',
        'Olive - Mixed vegetation',
        'Black - Shadows/Dark areas',
        'Purple - Special features',
        'Teal - Unique structures',
        'Olive-Yellow - Agricultural areas',
        'Orange - Urban agriculture',
        'Deep Pink - Highlight features',
        'Yellow - High-visibility markers',
    ]
    for c in colors_info:
        pdf.bullet(c)

    # ───────────────────── 7. FILE REFERENCE ─────────────────────
    pdf.add_page()
    pdf.section_title('7. Complete File Reference')

    pdf.subsection_title('Entry Points')

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'main.py (261 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Main CLI entry point with 3 modes: (1) Process image sequence, (2) Process single '
        'video, (3) Batch process folder. Includes resolution-adaptive parameter scaling and '
        'automatic directory-to-batch mode switching.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'batch_fast.py (183 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Optimized batch processor that downscales frames to 480px for fast segmentation. '
        'Features auto-skip for completed clips and 120x speedup over original pipeline.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'generate_sample.py (61 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Creates synthetic demo video with moving shapes (bouncing circle, static rectangle) '
        'for testing segmentation without real video data.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'run_preview.py (15 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text('Quick preview script that processes 150 frames (5 seconds) of a traffic video.')

    pdf.subsection_title('Core Modules (modules/ package)')

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'segmentation.py (299 lines) - 9 functions', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Core segmentation module containing: kmeans_segmentation(), otsu_threshold_segmentation(), '
        'multi_threshold_segmentation(), adaptive_threshold_segmentation(), spatial_kmeans_segmentation(), '
        'get_initial_segmentation(), labels_to_colored_mask(), graph_segmentation(), '
        'robust_color_segmentation(). The graph_segmentation() function implements the primary '
        'Bilateral Filter + Felzenszwalb + K-Means pipeline.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'temporal.py (323 lines) - 1 class + 2 functions', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'TemporalConsistencyEnforcer class with methods: compute_frame_difference(), '
        'compute_temporal_penalty(), apply_exponential_smoothing(), apply_temporal_window_voting(), '
        'detect_large_changes(), propagate_labels(), process_frame(), smooth_thresholds(), reset(). '
        'Also includes standalone apply_temporal_consistency() and compute_temporal_stability_index().'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'postprocessing.py (305 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Post-processing pipeline: DBSCAN noise removal, small region removal, morphological '
        'operations (opening/closing), hole filling, boundary smoothing, gradient-based refinement.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'preprocessing.py (225 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text('Frame preprocessing: normalization, color space conversion, noise reduction.')

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'ciwp_pso.py (420 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Chaotic Inertia Weight Particle Swarm Optimization for threshold optimization. '
        'Implements CIWP-PSO with adaptive swarm behavior.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'annealing.py (322 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text(
        'Simulated Annealing optimizer for segmentation parameter refinement. '
        'Uses adaptive cooling schedule.'
    )

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'evaluation.py (324 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text('Segmentation quality metrics and evaluation functions.')

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(0, 70, 150)
    pdf.cell(0, 7, 'video_utils.py (253 lines)', new_x="LMARGIN", new_y="NEXT")
    pdf.body_text('Video I/O utilities for reading, writing, and frame extraction.')

    # ───────────────────── 8. DEPENDENCIES ─────────────────────
    pdf.add_page()
    pdf.section_title('8. Dependencies')

    pdf.table_row('Package', 'Purpose', bold=True)
    pdf.table_row('opencv-python (cv2)', 'Video I/O, image processing, bilateral filter')
    pdf.table_row('numpy', 'Array operations, numerical computing')
    pdf.table_row('scikit-learn', 'K-Means clustering, DBSCAN')
    pdf.table_row('scikit-image', 'Felzenszwalb segmentation, img_as_float')
    pdf.table_row('scipy', 'Morphological operations, ndimage')
    pdf.table_row('Python 3.14', 'Runtime')

    pdf.ln(8)
    pdf.section_title('9. How to Run')

    pdf.subsection_title('Interactive Mode')
    pdf.code_block('python3 main.py')
    pdf.body_text('This launches a menu with 3 options: process images, single video, or folder of videos.')

    pdf.subsection_title('Fast Batch Processing (Recommended)')
    pdf.code_block('python3 batch_fast.py')
    pdf.body_text(
        'Processes all clips in datasets/Aerial_Small/ with 480px downscaling. '
        'Output goes to output/vis_drone_results/. Auto-skips completed clips.'
    )

    pdf.subsection_title('Quick Preview')
    pdf.code_block('python3 run_preview.py')
    pdf.body_text('Processes 5 seconds of a traffic video for quick testing.')

    pdf.subsection_title('Generate Sample Data')
    pdf.code_block('python3 generate_sample.py')
    pdf.body_text('Creates a synthetic demo video for testing without real data.')

    # ───────────────────── SAVE ─────────────────────
    output_path = "QUASAR_Implementation_Summary.pdf"
    pdf.output(output_path)
    print(f"PDF saved to: {os.path.abspath(output_path)}")
    print(f"Total pages: {pdf.page_no()}")


if __name__ == "__main__":
    generate_pdf()
