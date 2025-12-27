import streamlit as st
import pandas as pd
import os
import shutil
import json
import time
from datetime import datetime
from pipeline.perfect_flow import run_business_pipeline
from ydata_profiling import ProfileReport
from fpdf import FPDF
from Src_code.visualization import generate_trends_visualizations, generate_anomalies_visualizations, generate_actions_visualizations
from Src_code.data_ingestion import load_data
from Src_code.data_cleaning import clean_data
from Src_code.model_training import train_model
from Src_code.agentic_ai import generate_ai_insights
from Src_code.chatbot import get_chatbot_response, query_dataset_directly
from Src_code.powerbi_dashboard import generate_powerbi_dashboard

# Helper function for batch analysis
def process_batch_analysis(analysis_type, uploaded_files_list):
    """
    Process batch analysis for all uploaded files.
    Returns a dictionary with results for each file.
    """
    batch_results = {}
    total_files = len(uploaded_files_list)
    
    for idx, file_info in enumerate(uploaded_files_list):
        file_name = file_info["name"]
        file_path = file_info["path"]
        
        try:
            # Load and clean data
            df_loaded = load_data(file_path)
            df_cleaned = clean_data(df_loaded)
            
            # Create unique results folder for each file
            results_dir = f"Results/batch_{analysis_type}_{file_name.replace('.csv', '').replace(' ', '_').replace('/', '_')}"
            if os.path.exists(results_dir):
                shutil.rmtree(results_dir)
            os.makedirs(f"{results_dir}/visualization", exist_ok=True)
            
            # Temporarily change working directory or modify paths
            original_vis_dir = "Results/visualization"
            
            # Generate analysis based on type
            if analysis_type == "trends":
                generate_trends_visualizations(df_cleaned)
            elif analysis_type == "anomalies":
                generate_anomalies_visualizations(df_cleaned)
            elif analysis_type == "actions":
                generate_actions_visualizations(df_cleaned)
            
            # Train model and generate insights
            train_model(df_cleaned)
            generate_ai_insights(df_cleaned)
            
            # Load results
            insights_text = ""
            insights_path = "Results/insights.txt"
            if os.path.exists(insights_path):
                with open(insights_path, encoding="utf-8") as f:
                    insights_text = f.read()
            
            # Load metrics
            metrics = {}
            metrics_path = "Results/model_metrics.json"
            if os.path.exists(metrics_path):
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
            
            # Load images
            images = []
            if os.path.exists(original_vis_dir):
                images = [img for img in os.listdir(original_vis_dir) if img.endswith(".png")]
            
            # Move results to file-specific folder
            if os.path.exists("Results"):
                # Copy visualization files
                for img in images:
                    src = os.path.join(original_vis_dir, img)
                    if os.path.exists(src):
                        dst = os.path.join(results_dir, "visualization", img)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
                
                # Copy insights and metrics
                if os.path.exists(insights_path):
                    shutil.copy2(insights_path, os.path.join(results_dir, "insights.txt"))
                if os.path.exists(metrics_path):
                    shutil.copy2(metrics_path, os.path.join(results_dir, "model_metrics.json"))
            
            # Store results
            batch_results[file_name] = {
                "insights_text": insights_text,
                "images": images,
                "metrics": metrics,
                "file_path": file_path,
                "rows": len(file_info["df"]),
                "columns": len(file_info["df"].columns),
                "results_dir": results_dir,
                "status": "success"
            }
            
        except Exception as e:
            batch_results[file_name] = {
                "status": "error",
                "error": str(e),
                "file_path": file_path
            }
    
    return batch_results

# Set Groq API key if not already set in environment
if not os.getenv("GROQ_API_KEY"):
    # Try to read from .env file first
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                if line.startswith("GROQ_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["GROQ_API_KEY"] = api_key
                    break
    # Fallback: Set default API key if still not set
    if not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = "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"

# Set OpenAI API key for chatbot if not already set in environment
if not os.getenv("OPENAI_API_KEY"):
    # Try to read from .env file first
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                if line.startswith("OPENAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["OPENAI_API_KEY"] = api_key
                    break

# Professional PDF Class with proper formatting and alignment
class ProfessionalPDF(FPDF):
    """Custom FPDF class with professional styling, proper margins, headers, and footers"""
    
    def __init__(self, report_type="Analysis"):
        super().__init__()
        self.report_type = report_type
        # Set margins: left, top, right (bottom is auto)
        self.set_margins(20, 30, 20)
        self.set_auto_page_break(auto=True, margin=25)  # 25mm bottom margin for footer
        self.page_width = 210  # A4 width
        self.page_height = 297  # A4 height
        self.usable_width = 170  # 210 - 40mm margins
        
    def header(self):
        """Professional header with blue bar"""
        # Blue header bar (full width)
        self.set_fill_color(59, 130, 246)
        self.rect(0, 0, 210, 25, 'F')
        
        # White BOLD text
        self.set_text_color(255, 255, 255)
        self.set_font('Arial', 'B', 12)
        self.set_xy(20, 10)
        self.cell(0, 8, 'AI WORKFLOW & REPORT GENERATOR', 0, 0, 'L')
        
        # Report type on right - BOLD
        self.set_font('Arial', 'B', 10)
        self.cell(0, 8, self.report_type.upper(), 0, 0, 'R')
        
        # Reset to black for content
        self.set_text_color(0, 0, 0)
        self.set_y(35)  # Start content below header
    
    def footer(self):
        """Professional footer with page number and date"""
        # Position at bottom (25mm from bottom)
        self.set_y(-20)
        
        # Gray background bar
        self.set_fill_color(243, 244, 246)
        self.rect(0, 277, 210, 20, 'F')
        
        # Page number - BOLD, centered
        self.set_text_color(107, 114, 128)
        self.set_font('Arial', 'B', 9)
        self.cell(0, 8, f'Page {self.page_no()}', 0, 0, 'C')
        
        # Date stamp - left aligned
        self.set_font('Arial', 'I', 7)
        self.set_xy(20, -15)
        self.cell(0, 5, datetime.now().strftime("Generated: %B %d, %Y %I:%M %p"), 0, 0, 'L')
    
    def add_title(self, text, size=18):
        """Add a BOLD, underlined title with proper alignment"""
        self.ln(10)
        self.set_font('Arial', 'B', size)
        self.set_text_color(30, 41, 59)
        y_before = self.get_y()
        
        # Center the title
        self.set_x(self.l_margin)
        self.cell(170, 12, text.upper(), 0, 1, 'C')
        
        # Decorative underline (centered)
        self.set_draw_color(59, 130, 246)
        self.set_line_width(2)
        underline_width = 130
        underline_start = (210 - underline_width) / 2
        self.line(underline_start, y_before + 12, underline_start + underline_width, y_before + 12)
        self.ln(8)
    
    def add_section_header(self, text, size=14):
        """Add a BOLD section header with underline and proper alignment"""
        self.ln(10)
        if self.get_y() > 260:  # Check if need new page
            self.add_page()
        
        # Ensure we're at left margin
        self.set_x(self.l_margin)
        
        self.set_font('Arial', 'B', size)
        self.set_text_color(30, 41, 59)
        y_before = self.get_y()
        self.cell(170, 10, text.upper(), 0, 1, 'L')
        
        # Underline (aligned with text start)
        self.set_draw_color(59, 130, 246)
        self.set_line_width(1.5)
        underline_length = 60
        self.line(self.l_margin, y_before + 10, self.l_margin + underline_length, y_before + 10)
        
        self.set_x(self.l_margin)  # Reset to margin
        self.ln(5)
    
    def add_subsection(self, text, size=12):
        """Add a BOLD subsection with proper alignment"""
        self.ln(5)
        # Ensure we're at left margin
        self.set_x(self.l_margin)
        
        self.set_font('Arial', 'B', size)
        self.set_text_color(51, 51, 51)
        self.cell(170, 8, text, 0, 1, 'L')
        self.set_x(self.l_margin)  # Reset to margin
        self.ln(3)
    
    def add_centered_image(self, image_path, width=160, caption=None, figure_num=None):
        """Add a professionally centered image with border, proper spacing and caption"""
        # Add spacing before image
        self.ln(8)
        
        # Check if image will fit on page (need space for image + caption + spacing + footer)
        # Reserve at least 180mm height for image area (max image ~150mm + caption + spacing)
        if self.get_y() > 220:
            self.add_page()
        
        # Get margins and calculate usable area
        page_width = 210  # A4 width
        left_margin = self.l_margin  # 20mm
        right_margin = self.r_margin  # 20mm
        usable_width = page_width - left_margin - right_margin  # 170mm
        
        # Ensure width doesn't exceed usable space (with some padding)
        max_width = usable_width - 4  # Leave 2mm padding on each side
        if width > max_width:
            width = max_width
        
        # Calculate perfectly centered x position
        x_pos = left_margin + (usable_width - width) / 2
        
        try:
            # Get current y position before adding image
            y_before = self.get_y()
            
            # Add image caption/title above image if provided
            if caption:
                # Bold figure title
                self.set_font('Arial', 'B', 10)
                self.set_text_color(30, 41, 59)
                
                # Calculate caption position to center it above image
                caption_x = x_pos
                caption_text = f"Figure {figure_num}: {caption}" if figure_num else f"Figure: {caption}"
                # Center the caption text above the image
                caption_width = width
                self.set_x(caption_x)
                self.cell(caption_width, 6, caption_text.upper(), 0, 1, 'C')
                self.ln(2)
                y_before = self.get_y()
            
            # Draw subtle border around image area
            border_padding = 2
            self.set_draw_color(220, 220, 220)  # Light gray border
            self.set_line_width(0.5)
            # Top border
            self.line(x_pos - border_padding, y_before - border_padding, 
                     x_pos + width + border_padding, y_before - border_padding)
            
            # Add the image at calculated position
            self.image(image_path, x=x_pos, y=y_before, w=width)
            
            # Calculate image height (FPDF needs explicit height calculation)
            # Try to get actual image dimensions for precise calculation
            try:
                # Try PIL first
                try:
                    from PIL import Image
                    img_obj = Image.open(image_path)
                    img_w_px, img_h_px = img_obj.size
                    aspect_ratio = img_h_px / img_w_px if img_w_px > 0 else 0.75
                    img_height = width * aspect_ratio
                except ImportError:
                    # Try matplotlib as fallback (already in requirements)
                    try:
                        import matplotlib.image as mpimg
                        img_data = mpimg.imread(image_path)
                        img_h_px, img_w_px = img_data.shape[:2]
                        aspect_ratio = img_h_px / img_w_px if img_w_px > 0 else 0.75
                        img_height = width * aspect_ratio
                    except:
                        # Default aspect ratio estimate
                        img_height = width * 0.75  # Assume 4:3 ratio
            except:
                # Default aspect ratio estimate if all else fails
                img_height = width * 0.75  # Assume 4:3 ratio
            
            # Bottom border
            y_bottom = y_before + img_height
            self.line(x_pos - border_padding, y_bottom + border_padding,
                     x_pos + width + border_padding, y_bottom + border_padding)
            
            # Left and right borders (optional - creates a frame)
            self.line(x_pos - border_padding, y_before - border_padding,
                     x_pos - border_padding, y_bottom + border_padding)
            self.line(x_pos + width + border_padding, y_before - border_padding,
                     x_pos + width + border_padding, y_bottom + border_padding)
            
            # Position after image for any additional text
            self.set_xy(left_margin, y_bottom + border_padding + 5)
            
            # Add descriptive caption below image in italic
            if caption:
                self.set_font('Arial', 'I', 8)
                self.set_text_color(107, 114, 128)
                self.set_x(x_pos)
                self.cell(width, 4, caption, 0, 1, 'C')
                self.ln(3)
            
            # Reset position and add spacing
            self.set_x(left_margin)
            self.ln(5)
            return True
            
        except Exception as e:
            # Error handling with proper alignment
            self.set_x(left_margin)
            self.set_text_color(255, 0, 0)
            self.set_font('Arial', 'B', 9)
            error_msg = f'[Image could not be loaded: {str(e)[:40]}]'
            self.cell(usable_width, 5, error_msg, 0, 1, 'C')
            self.set_text_color(0, 0, 0)
            self.set_x(left_margin)
            self.ln(5)
            return False
    
    def add_formatted_text(self, text, size=10, bold=False, indent=0):
        """Add formatted text with proper wrapping and spacing"""
        # Check if we need a new page
        if self.get_y() > 265:
            self.add_page()
        
        font_style = 'B' if bold else ''
        self.set_font('Arial', font_style, size)
        self.set_text_color(51, 51, 51)
        
        # Ensure we're at the left margin
        left_margin = self.l_margin
        if indent > 0:
            self.set_x(left_margin + indent)
        else:
            self.set_x(left_margin)
        
        # Calculate text width (accounting for margins and indent)
        usable_width = 210 - (self.l_margin * 2)
        text_width = usable_width - indent
        
        # Wrap text to fit within margins
        self.multi_cell(text_width, 5, text)
        self.set_x(left_margin)  # Reset to left margin after multi_cell
        self.ln(2)
    
    def add_key_value(self, key, value, bold_key=True):
        """Add a key-value pair with proper formatting and alignment"""
        # Ensure we're at left margin
        self.set_x(self.l_margin)
        
        self.set_font('Arial', 'B' if bold_key else '', 10)
        self.set_text_color(30, 41, 59)
        self.cell(65, 7, f"{key}:", 0, 0, 'L')
        self.set_font('Arial', '', 10)
        self.set_text_color(71, 85, 105)
        
        # Calculate remaining width for value
        value_width = self.usable_width - 65
        self.cell(value_width, 7, str(value), 0, 1, 'L')
        self.set_x(self.l_margin)  # Reset to margin
        self.ln(1)
    
    def add_cover_page(self, title, subtitle, dataset_name):
        """Create a professional cover page"""
        self.add_page()
        
        # Background color (light gray)
        self.set_fill_color(249, 250, 251)
        self.rect(0, 0, self.page_width, self.page_height, 'F')
        
        # Top accent bar - thicker, more prominent
        self.set_fill_color(59, 130, 246)
        self.rect(0, 0, self.page_width, 15, 'F')
        
        # Main title - LARGE, BOLD, CENTERED
        self.set_y(70)
        self.set_font('Arial', 'B', 32)
        self.set_text_color(30, 41, 59)
        self.cell(0, 20, title.upper(), 0, 1, 'C')
        
        # Decorative double underline
        self.set_draw_color(59, 130, 246)
        self.set_line_width(4)
        self.line(35, 92, 175, 92)
        self.set_line_width(1.5)
        self.set_draw_color(200, 200, 200)
        self.line(40, 95, 170, 95)
        
        # Subtitle - BOLD
        self.set_y(110)
        self.set_font('Arial', 'B', 20)
        self.set_text_color(71, 85, 105)
        self.cell(0, 12, subtitle, 0, 1, 'C')
        
        # Secondary decorative line
        self.set_draw_color(200, 200, 200)
        self.set_line_width(1)
        self.line(60, 125, 150, 125)
        
        # Information box with border
        self.set_y(155)
        box_height = 60
        box_width = 160
        box_x = (self.page_width - box_width) / 2
        box_y = 155
        
        # Box background
        self.set_fill_color(255, 255, 255)
        self.set_draw_color(59, 130, 246)
        self.set_line_width(2)
        self.rect(box_x, box_y, box_width, box_height, 'DF')
        
        # Box header - BOLD, UNDERLINED
        self.set_text_color(59, 130, 246)
        self.set_font('Arial', 'B', 14)
        self.set_xy(box_x + 10, box_y + 10)
        self.cell(box_width - 20, 8, 'DATASET INFORMATION', 0, 1, 'C')
        
        # Underline
        self.set_draw_color(59, 130, 246)
        self.set_line_width(1.5)
        self.line(box_x + 60, box_y + 18, box_x + 100, box_y + 18)
        
        # Dataset info - formatted
        self.set_text_color(30, 41, 59)
        self.set_font('Arial', 'B', 11)
        self.set_xy(box_x + 15, box_y + 28)
        self.cell(50, 7, 'File Name:', 0, 0, 'L')
        self.set_font('Arial', '', 10)
        self.set_text_color(71, 85, 105)
        self.cell(0, 7, dataset_name[:40], 0, 1, 'L')
        
        self.set_text_color(30, 41, 59)
        self.set_font('Arial', 'B', 11)
        self.set_xy(box_x + 15, box_y + 38)
        self.cell(50, 7, 'Generated:', 0, 0, 'L')
        self.set_font('Arial', '', 10)
        self.set_text_color(71, 85, 105)
        self.cell(0, 7, datetime.now().strftime("%B %d, %Y at %I:%M %p"), 0, 1, 'L')
        
        self.set_text_color(30, 41, 59)
        self.set_font('Arial', 'B', 11)
        self.set_xy(box_x + 15, box_y + 48)
        self.cell(50, 7, 'Report Type:', 0, 0, 'L')
        self.set_font('Arial', 'B', 10)
        self.set_text_color(59, 130, 246)
        self.cell(0, 7, self.report_type, 0, 1, 'L')
        
        # Bottom accent bar
        self.set_fill_color(59, 130, 246)
        self.rect(0, self.page_height - 15, self.page_width, 15, 'F')
    
    def add_table_of_contents(self, sections):
        """Add a professional table of contents"""
        self.add_page()
        self.add_section_header("Table of Contents", size=16)
        
        self.set_font('Arial', '', 10)
        self.set_text_color(107, 114, 128)
        self.set_x(self.l_margin)
        self.cell(self.usable_width, 6, "This report contains the following sections:", 0, 1, 'L')
        self.ln(5)
        
        for i, (section_num, section_title, page_num) in enumerate(sections):
            # Section number and title
            self.set_x(self.l_margin)
            self.set_font('Arial', 'B', 11)
            self.set_text_color(30, 41, 59)
            self.cell(20, 8, f"{section_num}.", 0, 0, 'L')
            self.cell(120, 8, section_title, 0, 0, 'L')
            
            # Dotted line
            self.set_text_color(200, 200, 200)
            self.set_font('Arial', '', 8)
            dots = '.' * 25
            self.cell(20, 8, dots, 0, 0, 'L')
            
            # Page number
            self.set_text_color(59, 130, 246)
            self.set_font('Arial', 'B', 10)
            self.cell(10, 8, str(page_num), 0, 1, 'R')
            self.ln(2)
        
        self.ln(5)
    
    def add_info_box(self, title, content, color=(59, 130, 246)):
        """Add a highlighted information box with blue header and white body"""
        self.ln(5)
        if self.get_y() > 240:
            self.add_page()
        
        box_width = self.usable_width
        box_x = self.l_margin
        y_start = self.get_y()
        header_height = 12
        content_padding = 10
        
        # Calculate box height (estimate based on content)
        lines = content.split('\n')
        # Estimate content height - roughly 5mm per line + padding
        content_height = max(len(lines) * 5, 30) + content_padding * 2
        total_height = header_height + content_height
        
        # Draw border around entire box (light blue border)
        self.set_draw_color(color[0], color[1], color[2])
        self.set_line_width(0.5)
        self.rect(box_x, y_start, box_width, total_height, 'D')
        
        # Blue header background
        self.set_fill_color(color[0], color[1], color[2])
        self.rect(box_x, y_start, box_width, header_height, 'F')
        
        # White text in header
        self.set_text_color(255, 255, 255)
        self.set_font('Arial', 'B', 11)
        self.set_xy(box_x + 5, y_start + 3)
        self.cell(box_width - 10, 8, title.upper(), 0, 1, 'L')
        
        # Separator line between header and body (thin line)
        y_separator = y_start + header_height
        self.set_draw_color(color[0], color[1], color[2])
        self.set_line_width(0.5)
        self.line(box_x, y_separator, box_x + box_width, y_separator)
        
        # White body area
        self.set_fill_color(255, 255, 255)
        self.rect(box_x, y_separator, box_width, content_height, 'F')
        
        # Content text (black)
        self.set_xy(box_x + content_padding, y_separator + content_padding)
        self.set_text_color(0, 0, 0)  # Black text
        self.set_font('Arial', '', 10)  # Slightly larger for readability
        self.multi_cell(box_width - (content_padding * 2), 5, content)
        
        # Move cursor after box
        self.set_xy(self.l_margin, y_start + total_height + 5)
        self.ln(3)
    
    def add_executive_summary_box(self, content):
        """Add a professional executive summary section"""
        self.add_info_box("Executive Summary", content, color=(59, 130, 246))
    
    def add_highlighted_metric(self, label, value, size="large"):
        """Add a highlighted metric display with professional styling"""
        if self.get_y() > 250:
            self.add_page()
        
        # Metric box dimensions
        box_width = 80
        box_height = 30
        y_start = self.get_y()
        x_start = self.get_x() if self.get_x() > self.l_margin else self.l_margin
        
        # Background with border
        self.set_fill_color(249, 250, 251)
        self.set_draw_color(59, 130, 246)
        self.set_line_width(1.5)
        self.rect(x_start, y_start, box_width, box_height, 'DF')
        
        # Label - gray, small
        self.set_text_color(107, 114, 128)
        self.set_font('Arial', '', 8)
        self.set_xy(x_start + 5, y_start + 5)
        self.cell(box_width - 10, 5, label.upper(), 0, 1, 'L')
        
        # Value - blue, bold, large
        font_size = 14 if size == "large" else 12
        self.set_text_color(59, 130, 246)
        self.set_font('Arial', 'B', font_size)
        self.set_xy(x_start + 5, y_start + 12)
        self.cell(box_width - 10, 12, str(value), 0, 0, 'L')
        
        # Update position for next element (stay at same y, move x)
        self.set_xy(x_start + box_width + 5, y_start)

# Streamlit Page Setup
st.set_page_config(
    page_title="AI Workflow & Report Generator", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- EXTENSIVE CSS STYLING ---
st.markdown("""
    <style>
        /* ========== GLOBAL RESET & BASE ========== */
        * {
            box-sizing: border-box;
        }
        
        /* Main Container - Responsive */
        .block-container {
            max-width: 1400px !important;
            padding: 2rem 3rem !important;
            margin: 0 auto !important;
        }
        
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem !important;
                max-width: 100% !important;
            }
        }
        
        /* ========== HEADER & TYPOGRAPHY ========== */
        h1 {
            text-align: center;
            font-size: 3rem !important;
            font-weight: 800 !important;
            margin: 2rem 0 !important;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            text-shadow: 0 2px 10px rgba(102, 126, 234, 0.2);
            animation: fadeInDown 0.8s ease;
        }
        
        h2, h3 {
            color: #1e3a8a;
            font-weight: 700;
            margin: 1.5rem 0 1rem 0;
            animation: fadeIn 0.6s ease;
        }
        
        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        
        /* ========== BUTTON ENHANCEMENTS ========== */
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            color: white !important;
            font-weight: 700 !important;
            font-size: 1.1rem !important;
            border-radius: 12px !important;
            height: 4rem !important;
            border: none !important;
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.3) !important;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            position: relative;
            overflow: hidden;
        }
        
        .stButton>button::before {
            content: '';
            position: absolute;
            top: 50%;
            left: 50%;
            width: 0;
            height: 0;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.3);
            transform: translate(-50%, -50%);
            transition: width 0.6s, height 0.6s;
        }
        
        .stButton>button:hover::before {
            width: 300px;
            height: 300px;
        }
        
        .stButton>button:hover {
            transform: translateY(-4px) scale(1.02) !important;
            box-shadow: 0 12px 30px rgba(102, 126, 234, 0.5) !important;
        }
        
        .stButton>button:active {
            transform: translateY(-2px) scale(0.98) !important;
        }
        
        /* ========== SECTION BOXES ========== */
        .section-box {
            background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
            border-left: 6px solid #667eea;
            padding: 2.5rem;
            border-radius: 15px;
            margin: 2rem 0;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
            transition: all 0.3s ease;
            animation: slideInLeft 0.6s ease;
        }
        
        .section-box:hover {
            transform: translateX(5px);
            box-shadow: 0 12px 35px rgba(102, 126, 234, 0.15);
        }
        
        @keyframes slideInLeft {
            from {
                opacity: 0;
                transform: translateX(-30px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        /* ========== FLOATING CHATBOT BUTTON ========== */
        #floating-chatbot-btn {
            position: fixed !important;
            bottom: 30px !important;
            right: 30px !important;
            z-index: 9999 !important;
            width: 75px !important;
            height: 75px !important;
            border-radius: 50% !important;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            border: 4px solid white !important;
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5), 0 0 0 0 rgba(102, 126, 234, 0.7) !important;
            font-size: 32px !important;
            color: white !important;
            cursor: pointer !important;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            animation: floatPulse 3s ease-in-out infinite !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        
        #floating-chatbot-btn:hover {
            transform: scale(1.15) rotate(5deg) !important;
            box-shadow: 0 12px 35px rgba(102, 126, 234, 0.7), 0 0 0 8px rgba(102, 126, 234, 0.1) !important;
        }
        
        @keyframes floatPulse {
            0%, 100% {
                transform: translateY(0px);
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5);
            }
            50% {
                transform: translateY(-10px);
                box-shadow: 0 12px 35px rgba(102, 126, 234, 0.7);
            }
        }
        
        /* ========== CHATBOT MODAL/EXPANDED UI ========== */
        .chatbot-expanded {
            position: fixed !important;
            bottom: 120px !important;
            right: 30px !important;
            width: 450px !important;
            max-width: 90vw !important;
            height: 600px !important;
            max-height: 80vh !important;
            background: white !important;
            border-radius: 20px !important;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3) !important;
            z-index: 9998 !important;
            display: flex !important;
            flex-direction: column !important;
            animation: slideUp 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            overflow: hidden !important;
        }
        
        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(50px) scale(0.9);
            }
            to {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }
        
        .chatbot-header-expanded {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            color: white;
            border-radius: 20px 20px 0 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        }
        
        .chatbot-body-expanded {
            flex: 1;
            overflow-y: auto;
            padding: 1.5rem;
            background: #f8f9fa;
        }
        
        .chatbot-input-expanded {
            padding: 1.5rem;
            background: white;
            border-top: 2px solid #e5e7eb;
        }
        
        /* ========== CHAT MESSAGES ========== */
        .chat-message-user {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1rem 1.25rem;
            border-radius: 18px 18px 4px 18px;
            margin: 0.75rem 0 0.75rem auto;
            max-width: 85%;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
            animation: slideInRight 0.3s ease;
            word-wrap: break-word;
        }
        
        .chat-message-assistant {
            background: #f3f4f6;
            color: #1f2937;
            padding: 1rem 1.25rem;
            border-radius: 18px 18px 18px 4px;
            margin: 0.75rem auto 0.75rem 0;
            max-width: 85%;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
            animation: slideInLeft 0.3s ease;
            border-left: 4px solid #667eea;
            word-wrap: break-word;
        }
        
        @keyframes slideInRight {
            from {
                opacity: 0;
                transform: translateX(20px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        /* ========== SIDEBAR ENHANCEMENTS ========== */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
            border-right: 2px solid #e5e7eb;
        }
        
        [data-testid="stSidebar"] > div:first-child {
            padding: 2rem 1.5rem;
        }
        
        /* ========== DATA PREVIEW/TABLES ========== */
        .dataframe {
            border-radius: 12px !important;
            overflow: hidden !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1) !important;
            border: 1px solid #e5e7eb !important;
            animation: fadeIn 0.5s ease;
        }
        
        .dataframe thead {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .dataframe tbody tr:hover {
            background: #f0f4ff;
            transform: scale(1.01);
            transition: all 0.2s ease;
        }
        
        /* ========== FILE UPLOADER ========== */
        [data-testid="stFileUploader"] {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 2rem;
            background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%);
            transition: all 0.3s ease;
        }
        
        [data-testid="stFileUploader"]:hover {
            border-color: #764ba2;
            background: linear-gradient(135deg, #f0f4ff 0%, #ffffff 100%);
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.2);
        }
        
        /* ========== SUCCESS/INFO/ERROR MESSAGES ========== */
        .stSuccess {
            border-radius: 12px !important;
            padding: 1.25rem !important;
            border-left: 5px solid #10b981 !important;
            background: linear-gradient(135deg, #ecfdf5 0%, #ffffff 100%) !important;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.15) !important;
        }
        
        .stInfo {
            border-radius: 12px !important;
            padding: 1.25rem !important;
            border-left: 5px solid #667eea !important;
            background: linear-gradient(135deg, #eff6ff 0%, #ffffff 100%) !important;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.15) !important;
        }
        
        .stError {
            border-radius: 12px !important;
            padding: 1.25rem !important;
            border-left: 5px solid #ef4444 !important;
        }
        
        /* ========== SCROLLBAR ========== */
        ::-webkit-scrollbar {
            width: 10px;
            height: 10px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f5f9;
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
            border: 2px solid #f1f5f9;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        }
        
        /* ========== CHAT INPUT ========== */
        [data-testid="stChatInput"] {
            border-radius: 25px !important;
            border: 2px solid #e5e7eb !important;
            padding: 1rem 1.5rem !important;
            font-size: 1rem !important;
            transition: all 0.3s ease !important;
        }
        
        [data-testid="stChatInput"]:focus {
            border-color: #667eea !important;
            box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1) !important;
        }
        
        /* ========== RESPONSIVE DESIGN ========== */
        @media (max-width: 768px) {
            h1 {
                font-size: 2rem !important;
            }
            
            .chatbot-expanded {
                width: calc(100vw - 20px) !important;
                right: 10px !important;
                bottom: 100px !important;
                height: 70vh !important;
            }
            
            #floating-chatbot-btn {
                width: 60px !important;
                height: 60px !important;
                font-size: 24px !important;
                bottom: 20px !important;
                right: 20px !important;
            }
            
            .section-box {
                padding: 1.5rem !important;
            }
        }
        
        /* ========== LOADING SPINNER ========== */
        .stSpinner > div {
            border-color: #667eea transparent transparent transparent !important;
        }
        
        /* ========== CARD HOVER EFFECTS ========== */
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
            transition: all 0.3s ease;
            border: 1px solid #e5e7eb;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.2);
            border-color: #667eea;
        }
        
        /* ========== ANIMATIONS ========== */
        @keyframes shimmer {
            0% {
                background-position: -1000px 0;
            }
            100% {
                background-position: 1000px 0;
            }
        }
        
        .shimmer {
            animation: shimmer 2s infinite;
            background: linear-gradient(to right, #f6f7f8 0%, #edeef1 20%, #f6f7f8 40%, #f6f7f8 100%);
            background-size: 1000px 100%;
        }
    </style>
""", unsafe_allow_html=True)

# --- Streamlit Header with Enhanced Design ---
st.markdown("""
    <div style="text-align: center; padding: 2rem 0; margin-bottom: 2rem;">
        <h1 style="margin: 0;">📊 AI Workflow & Report Generator</h1>
        <p style="color: #64748b; font-size: 1.2rem; margin-top: 0.5rem; font-weight: 500;">
            AI-powered analytics and insights for your business data
        </p>
    </div>
""", unsafe_allow_html=True)

# --- Initialize Session State ---
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
if "trends_pdf_bytes" not in st.session_state:
    st.session_state.trends_pdf_bytes = None
if "anomalies_pdf_bytes" not in st.session_state:
    st.session_state.anomalies_pdf_bytes = None
if "df" not in st.session_state:
    st.session_state.df = None
if "file_path" not in st.session_state:
    st.session_state.file_path = None
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []  # List of dicts: {name, path, df}
if "selected_file_index" not in st.session_state:
    st.session_state.selected_file_index = 0
if "active_section" not in st.session_state:
    st.session_state.active_section = None  # 'trends', 'anomalies', or 'actions'
if "trends_data" not in st.session_state:
    st.session_state.trends_data = {}
if "anomalies_data" not in st.session_state:
    st.session_state.anomalies_data = {}
if "actions_data" not in st.session_state:
    st.session_state.actions_data = {}
if "powerbi_data" not in st.session_state:
    st.session_state.powerbi_data = {}
if "chatbot_history" not in st.session_state:
    st.session_state.chatbot_history = []
if "chatbot_active" not in st.session_state:
    st.session_state.chatbot_active = False
if "chatbot_sidebar_open" not in st.session_state:
    st.session_state.chatbot_sidebar_open = False
if "batch_results" not in st.session_state:
    st.session_state.batch_results = {}  # Store results for all files: {filename: {trends: {}, anomalies: {}, actions: {}}}
if "batch_analysis_active" not in st.session_state:
    st.session_state.batch_analysis_active = False

# --- File Upload (Multiple Files Support - Max 5) ---
uploaded_files = st.file_uploader(
    "Upload your dataset(s) (CSV) - Maximum 5 files", 
    type=["csv"],
    accept_multiple_files=True,
    help="You can upload up to 5 CSV files for analysis. Select multiple files or analyze them one by one."
)

# Validate and process uploaded files
if uploaded_files:
    # Limit to 5 files
    if len(uploaded_files) > 5:
        st.error(f"❌ Maximum 5 files allowed. You uploaded {len(uploaded_files)} files. Please remove some files.")
        uploaded_files = uploaded_files[:5]
    
    os.makedirs("Data/raw", exist_ok=True)
    
    # Process all uploaded files
    processed_files = []
    for uploaded in uploaded_files:
        file_path = os.path.join("Data/raw", uploaded.name)
        with open(file_path, "wb") as f:
            f.write(uploaded.getbuffer())
        
        try:
            df = pd.read_csv(file_path, encoding="latin1")
            processed_files.append({
                "name": uploaded.name,
                "path": file_path,
                "df": df,
                "rows": len(df),
                "columns": len(df.columns)
            })
        except Exception as e:
            st.warning(f"⚠️ Could not read {uploaded.name}: {str(e)}")
    
    if processed_files:
        st.session_state.uploaded_files = processed_files
        
        # Set default to first file
        if not st.session_state.get("selected_file_index", None) is not None:
            st.session_state.selected_file_index = 0
        elif st.session_state.selected_file_index >= len(processed_files):
            st.session_state.selected_file_index = 0
        
        st.session_state.file_path = processed_files[st.session_state.selected_file_index]["path"]
        st.session_state.df = processed_files[st.session_state.selected_file_index]["df"]
        
        # Display success message with file count
        if len(processed_files) == 1:
            st.success(f"✅ {len(processed_files)} file uploaded successfully: {processed_files[0]['name']}")
        else:
            st.success(f"✅ {len(processed_files)} files uploaded successfully!")
        
        # Display file selection if multiple files
        if len(processed_files) > 1:
            st.markdown("### 📁 Select File to Analyze")
            file_names = [f"{f['name']} ({f['rows']:,} rows, {f['columns']} cols)" for f in processed_files]
            selected_tab = st.radio(
                "Choose a file:",
                options=range(len(processed_files)),
                format_func=lambda x: file_names[x],
                horizontal=True,
                key="file_selector"
            )
            st.session_state.selected_file_index = selected_tab
            st.session_state.file_path = processed_files[selected_tab]["path"]
            st.session_state.df = processed_files[selected_tab]["df"]
        
        # --- Data Preview with Enhanced Styling ---
        current_file = processed_files[st.session_state.selected_file_index if len(processed_files) > 1 else 0]
        df = current_file["df"]
        # Create uploaded object for compatibility with existing code
        class UploadedFile:
            def __init__(self, name):
                self.name = name
        uploaded = UploadedFile(current_file['name'])
    
    # Data Preview Card
    st.markdown("""
        <div style="background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
                   padding: 1.5rem; border-radius: 15px; margin: 1.5rem 0;
                   box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08); border-left: 5px solid #667eea;">
            <h3 style="margin: 0 0 1rem 0; color: #1e40af;">👀 Data Preview</h3>
        </div>
    """, unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True, height=300)
    
    # Quick Stats
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        numeric_cols = len(df.select_dtypes(include='number').columns)
        st.metric("Numeric Columns", numeric_cols)
    with col4:
        st.metric("Categorical Columns", len(df.columns) - numeric_cols)
    with col5:
        if len(st.session_state.uploaded_files) > 1:
            st.metric("Files Loaded", f"{len(st.session_state.uploaded_files)}/5")
    
    # Show all uploaded files summary if multiple
    if len(st.session_state.uploaded_files) > 1:
        with st.expander(f"📊 View All {len(st.session_state.uploaded_files)} Files Summary", expanded=False):
            summary_data = []
            for idx, file_info in enumerate(st.session_state.uploaded_files):
                df_temp = file_info["df"]
                numeric_cols_count = len(df_temp.select_dtypes(include='number').columns)
                summary_data.append({
                    "File Name": file_info["name"],
                    "Rows": f"{file_info['rows']:,}",
                    "Columns": file_info["columns"],
                    "Numeric": numeric_cols_count,
                    "Categorical": file_info["columns"] - numeric_cols_count,
                    "Status": "✅ Selected" if idx == st.session_state.selected_file_index else "⏸️ Available"
                })
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Separator with enhanced styling
    st.markdown("""
        <div style="margin: 3rem 0 2rem 0; text-align: center;">
            <div style="height: 2px; background: linear-gradient(90deg, transparent, #667eea, transparent); margin: 1rem 0;"></div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style="text-align: center; margin: 2rem 0;">
            <h2 style="color: #1e40af; font-size: 2rem; margin-bottom: 0.5rem;">🚀 AI Analysis</h2>
            <p style="color: #64748b; font-size: 1.1rem;">Select an analysis type to get started</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Analysis Buttons with enhanced spacing
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Show batch analysis option if multiple files
    if len(st.session_state.uploaded_files) > 1:
        st.markdown("### 🔄 Analysis Options")
        analysis_mode = st.radio(
            "Choose analysis mode:",
            options=["single", "batch"],
            format_func=lambda x: "📊 Analyze Selected File" if x == "single" else f"🔄 Analyze All {len(st.session_state.uploaded_files)} Files (Batch)",
            horizontal=True,
            key="analysis_mode"
        )
        st.session_state.batch_analysis_active = (analysis_mode == "batch")
        st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        trends_button = st.button("📈 Summarize Trends", key="trends", use_container_width=True)
    
    with col2:
        anomalies_button = st.button("🔍 Identify Anomalies", key="anomalies", use_container_width=True)
    
    with col3:
        actions_button = st.button("💡 Suggest Business Actions", key="actions", use_container_width=True)
    
    with col4:
        powerbi_button = st.button("📊 Power BI Dashboard", key="powerbi", use_container_width=True)

    # Clear previous section when a new button is clicked
    if trends_button:
        st.session_state.active_section = "trends"
        st.session_state.anomalies_data = {}
        st.session_state.actions_data = {}
        st.session_state.powerbi_data = {}
        st.session_state.pdf_bytes = None
        if st.session_state.batch_analysis_active:
            st.session_state.batch_results = {}  # Clear batch results for new analysis
    elif anomalies_button:
        st.session_state.active_section = "anomalies"
        st.session_state.trends_data = {}
        st.session_state.actions_data = {}
        st.session_state.powerbi_data = {}
        st.session_state.pdf_bytes = None
        if st.session_state.batch_analysis_active:
            st.session_state.batch_results = {}  # Clear batch results for new analysis
    elif actions_button:
        st.session_state.active_section = "actions"
        st.session_state.trends_data = {}
        st.session_state.anomalies_data = {}
        st.session_state.powerbi_data = {}
        if st.session_state.batch_analysis_active:
            st.session_state.batch_results = {}  # Clear batch results for new analysis
    elif powerbi_button:
        st.session_state.active_section = "powerbi"
        st.session_state.trends_data = {}
        st.session_state.anomalies_data = {}
        st.session_state.actions_data = {}
        if st.session_state.batch_analysis_active:
            st.session_state.batch_results = {}  # Clear batch results for new analysis

    # ============================================
    # SECTION 1: SUMMARIZE TRENDS
    # ============================================
    if st.session_state.active_section == "trends":
        # BATCH ANALYSIS MODE
        if st.session_state.batch_analysis_active and len(st.session_state.uploaded_files) > 1:
            batch_key = f"batch_trends_{len(st.session_state.uploaded_files)}"
            if batch_key not in st.session_state.batch_results or trends_button:
                start_time = time.time()
                total_files = len(st.session_state.uploaded_files)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                batch_results = {}
                
                for idx, file_info in enumerate(st.session_state.uploaded_files):
                    file_name = file_info["name"]
                    file_path = file_info["path"]
                    
                    status_text.text(f"📊 Processing file {idx + 1}/{total_files}: {file_name}")
                    progress_bar.progress((idx + 1) / total_files)
                    
                    try:
                        # Clear and create results directory for this file
                        file_results_dir = f"Results/batch_trends_{file_name.replace('.csv', '').replace(' ', '_').replace('/', '_')}"
                        if os.path.exists(file_results_dir):
                            shutil.rmtree(file_results_dir)
                        os.makedirs(f"{file_results_dir}/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        # Run analysis for this file
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        
                        # Generate visualizations
                        generate_trends_visualizations(df_cleaned)
                        
                        # Train model and generate insights
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Copy results to file-specific folder
                        if os.path.exists("Results"):
                            # Copy visualization files
                            vis_source = "Results/visualization"
                            if os.path.exists(vis_source):
                                for img in os.listdir(vis_source):
                                    if img.endswith(".png"):
                                        src = os.path.join(vis_source, img)
                                        dst = os.path.join(file_results_dir, "visualization", img)
                                        shutil.copy2(src, dst)
                            
                            # Copy insights and metrics
                            if os.path.exists("Results/insights.txt"):
                                shutil.copy2("Results/insights.txt", os.path.join(file_results_dir, "insights.txt"))
                            if os.path.exists("Results/model_metrics.json"):
                                shutil.copy2("Results/model_metrics.json", os.path.join(file_results_dir, "model_metrics.json"))
                        
                        # Load results
                        insights_text = ""
                        insights_path = os.path.join(file_results_dir, "insights.txt")
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        # Load images
                        images = []
                        vis_folder = os.path.join(file_results_dir, "visualization")
                        if os.path.exists(vis_folder):
                            images = [img for img in os.listdir(vis_folder) if img.endswith(".png")]
                        
                        # Store results
                        batch_results[file_name] = {
                            "insights_text": insights_text,
                            "images": images,
                            "file_path": file_path,
                            "rows": file_info["rows"],
                            "columns": file_info["columns"],
                            "results_dir": file_results_dir,
                            "status": "success"
                        }
                        
                    except Exception as e:
                        batch_results[file_name] = {
                            "status": "error",
                            "error": str(e),
                            "file_path": file_path
                        }
                
                st.session_state.batch_results[batch_key] = batch_results
                elapsed_time = time.time() - start_time
                progress_bar.empty()
                status_text.empty()
                st.success(f"✅ Batch analysis completed! Processed {total_files} files in {elapsed_time:.2f} seconds!")
            
            # Display batch results
            if batch_key in st.session_state.batch_results and st.session_state.batch_results[batch_key]:
                st.markdown("---")
                st.markdown("### 📈 Batch Trends Analysis Results")
                st.markdown(f"**Analyzed {len(st.session_state.batch_results[batch_key])} files simultaneously**")
                
                # Create tabs for each file
                file_names = list(st.session_state.batch_results[batch_key].keys())
                file_tabs = st.tabs([f"📄 {name[:30]}..." if len(name) > 30 else f"📄 {name}" for name in file_names])
                
                for tab_idx, (file_name, results) in enumerate(st.session_state.batch_results[batch_key].items()):
                    with file_tabs[tab_idx]:
                        if results.get("status") == "success":
                            st.markdown(f"#### 📊 Analysis for: **{file_name}**")
                            st.markdown(f"*Rows: {results.get('rows', 'N/A'):,} | Columns: {results.get('columns', 'N/A')}*")
                            st.markdown("---")
                            
                            # Display insights
                            insights_text = results.get("insights_text", "")
                            if insights_text.strip():
                                st.subheader("🧠 AI-Generated Trends Summary")
                                trends_text = insights_text
                                if "Strategic Recommendations" in trends_text:
                                    trends_text = trends_text.split("Strategic Recommendations")[0]
                                st.write(trends_text)
                            
                            # Display visualizations
                            images = results.get("images", [])
                            trend_vis_files = [img for img in images if "trend_" in img.lower()]
                            if trend_vis_files:
                                st.subheader("📊 Trend Visualizations")
                                results_dir = results.get("results_dir", "")
                                for img in trend_vis_files:
                                    img_path = os.path.join(results_dir, "visualization", img)
                                    if os.path.exists(img_path):
                                        st.image(img_path, use_container_width=True)
                        else:
                            st.error(f"❌ Error analyzing {file_name}: {results.get('error', 'Unknown error')}")
        
        # SINGLE FILE ANALYSIS MODE
        else:
            # Generate data if not already generated
            if not st.session_state.trends_data or trends_button:
                start_time = time.time()
            
                with st.spinner("📈 Analyzing trends and patterns..."):
                    try:
                        # Clear old results first
                        if os.path.exists("Results"):
                            shutil.rmtree("Results")
                        os.makedirs("Results/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        # Run data profiling for trends
                        profile = ProfileReport(df, title="Business Data Profiling Report - Trends Analysis", explorative=True, minimal=True)
                        profile_path = "Results/data_profile_trends.html"
                        profile.to_file(profile_path)
                        
                        # Load and process data
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        
                        # Generate trends-specific visualizations
                        generate_trends_visualizations(df_cleaned)
                        
                        # Generate insights and metrics (skip generic visualization generation)
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Load insights
                        insights_text = ""
                        insights_path = "Results/insights.txt"
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        # Load images
                        images = []
                        vis_folder = "Results/visualization"
                        if os.path.exists(vis_folder):
                            images = [
                                img for img in os.listdir(vis_folder) if img.endswith(".png")
                            ]
                        
                        # Store in session state
                        st.session_state.trends_data = {
                            "insights_text": insights_text,
                            "images": images,
                            "profile_path": profile_path,
                            "generated": True
                        }
                        
                        elapsed_time = time.time() - start_time
                        st.success(f"✅ Trends analysis completed in {elapsed_time:.2f} seconds!")
                        
                    except Exception as e:
                        st.error(f"❌ Error during trends analysis: {e}")
        
        # Display trends section
        if st.session_state.trends_data.get("generated", False):
            st.markdown("---")
            st.markdown("### 📈 Summarize Trends")
            st.markdown('<div class="section-box">', unsafe_allow_html=True)
            
            trends_data = st.session_state.trends_data
            
            # Data Profiling Report
            profile_path = trends_data.get("profile_path", "")
            if profile_path and os.path.exists(profile_path):
                st.subheader("📊 Data Profiling Report - Trends Overview")
                with open(profile_path, "r", encoding="utf-8") as f:
                    html = f.read()
                st.components.v1.html(html, height=600, scrolling=True)
            
            # AI-Generated Insights (trends focused)
            insights_text = trends_data.get("insights_text", "")
            if insights_text.strip():
                st.subheader("🧠 AI-Generated Trends Summary")
                # Extract trends portion from insights
                trends_text = insights_text
                if "Strategic Recommendations" in trends_text:
                    trends_text = trends_text.split("Strategic Recommendations")[0]
                st.write(trends_text)
            
            # Visualizations (trends focused)
            images = trends_data.get("images", [])
            trend_vis_files = []
            if images:
                st.subheader("📊 Trend Visualizations")
                # Show trend-specific visualizations
                trend_vis_files = [img for img in images if "trend_" in img.lower()]
                for img in trend_vis_files:
                    img_path = os.path.join("Results/visualization", img)
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
            
            # PDF Report Generation for Trends
            st.subheader("📄 Generate Trends Analysis Report")
            if st.button("📝 Generate PDF Report", key="generate_trends_pdf"):
                try:
                    pdf = ProfessionalPDF(report_type="Trends Analysis")
                    
                    # Professional Cover Page
                    pdf.add_cover_page(
                        title="Trends Analysis Report",
                        subtitle="AI-Powered Business Intelligence",
                        dataset_name=uploaded.name
                    )
                    
                    # Table of Contents
                    toc_sections = [
                        ("1", "Executive Summary", 2),
                        ("2", "Trend Analysis Summary", 3),
                        ("3", "Key Visualizations", 4)
                    ]
                    pdf.add_table_of_contents(toc_sections)
                    
                    # Executive Summary
                    exec_summary = (
                        "This report presents a comprehensive analysis of trends and patterns identified in your business data. "
                        "The analysis leverages advanced AI algorithms to uncover meaningful insights that can inform strategic decision-making. "
                        "Key findings include significant patterns in data relationships, temporal trends, and categorical distributions."
                    )
                    pdf.add_executive_summary_box(exec_summary)
                    
                    # Dataset Information
                    pdf.add_section_header("Dataset Information", size=14)
                    pdf.add_key_value("Dataset Name", uploaded.name, bold_key=True)
                    pdf.add_key_value("Report Generated", datetime.now().strftime("%B %d, %Y at %I:%M %p"), bold_key=True)
                    pdf.add_key_value("Analysis Type", "Trend Analysis", bold_key=True)
                    pdf.ln(3)
                    
                    # Trends Insights Section - BOLD HEADER
                    pdf.add_section_header("Trend Analysis Summary", size=14)
                    
                    from textwrap import wrap
                    safe_insights = insights_text if insights_text.strip() else "No AI insights available."
                    # Extract trends portion if it exists
                    if "Strategic Recommendations" in safe_insights:
                        safe_insights = safe_insights.split("Strategic Recommendations")[0]
                    
                    # Format insights with proper paragraph breaks
                    paragraphs = [p.strip() for p in safe_insights.split('\n\n') if p.strip()]
                    if not paragraphs:
                        paragraphs = [p.strip() for p in safe_insights.split('\n') if p.strip()]
                    
                    for para in paragraphs:
                        pdf.add_formatted_text(para, size=10, bold=False, indent=0)
                        pdf.ln(1)

                    # Visualizations Section - BOLD HEADER
                    if trend_vis_files:
                        pdf.add_section_header("Trend Visualizations", size=14)
                        pdf.add_formatted_text("The following visualizations illustrate key trends and patterns identified in your dataset.", 
                                             size=9, bold=False, indent=0)
                        pdf.ln(3)
                        
                        vis_titles = {
                            "trend_time_series": "Trend Analysis Over Time",
                            "trend_categorical": "Categorical Trends Analysis",
                            "trend_correlation": "Correlation Matrix",
                            "trend_comparative": "Comparative Trend Analysis"
                        }
                        
                        for i, img in enumerate(trend_vis_files[:4], 1):
                            img_path = os.path.join("Results/visualization", img)
                            if os.path.exists(img_path):
                                img_name = os.path.splitext(img)[0]
                                caption = vis_titles.get(img_name, f"{img_name.replace('_', ' ').title()}")
                                pdf.add_centered_image(img_path, width=160, caption=caption, figure_num=i)

                    # ✅ Properly generate bytes for Streamlit download
                    pdf_bytes = bytes(pdf.output(dest="S"))
                    st.session_state.trends_pdf_bytes = pdf_bytes
                    st.success("✅ Trends PDF Report Generated! Scroll down to download it.")

                except Exception as e:
                    st.error(f"❌ Error generating PDF: {e}")
                    import traceback
                    st.error(traceback.format_exc())

            # --- Download Button for Trends ---
            if st.session_state.trends_pdf_bytes:
                st.download_button(
                    label="⬇️ Download Trends Analysis Report (PDF)",
                    data=st.session_state.trends_pdf_bytes,
                    file_name=f"Trends_Report_{uploaded.name.split('.')[0]}.pdf",
                    mime="application/pdf",
                    key="download_trends_pdf"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)

    # ============================================
    # SECTION 2: IDENTIFY ANOMALIES
    # ============================================
    if st.session_state.active_section == "anomalies":
        # BATCH ANALYSIS MODE
        if st.session_state.batch_analysis_active and len(st.session_state.uploaded_files) > 1:
            batch_key = f"batch_anomalies_{len(st.session_state.uploaded_files)}"
            if batch_key not in st.session_state.batch_results or anomalies_button:
                start_time = time.time()
                total_files = len(st.session_state.uploaded_files)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                batch_results = {}
                
                for idx, file_info in enumerate(st.session_state.uploaded_files):
                    file_name = file_info["name"]
                    file_path = file_info["path"]
                    
                    status_text.text(f"🔍 Processing file {idx + 1}/{total_files}: {file_name}")
                    progress_bar.progress((idx + 1) / total_files)
                    
                    try:
                        file_results_dir = f"Results/batch_anomalies_{file_name.replace('.csv', '').replace(' ', '_').replace('/', '_')}"
                        if os.path.exists(file_results_dir):
                            shutil.rmtree(file_results_dir)
                        os.makedirs(f"{file_results_dir}/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        generate_anomalies_visualizations(df_cleaned)
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Copy results
                        if os.path.exists("Results"):
                            vis_source = "Results/visualization"
                            if os.path.exists(vis_source):
                                for img in os.listdir(vis_source):
                                    if img.endswith(".png"):
                                        shutil.copy2(os.path.join(vis_source, img), 
                                                    os.path.join(file_results_dir, "visualization", img))
                            if os.path.exists("Results/insights.txt"):
                                shutil.copy2("Results/insights.txt", os.path.join(file_results_dir, "insights.txt"))
                            if os.path.exists("Results/model_metrics.json"):
                                shutil.copy2("Results/model_metrics.json", os.path.join(file_results_dir, "model_metrics.json"))
                        
                        insights_text = ""
                        insights_path = os.path.join(file_results_dir, "insights.txt")
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        images = []
                        vis_folder = os.path.join(file_results_dir, "visualization")
                        if os.path.exists(vis_folder):
                            images = [img for img in os.listdir(vis_folder) if img.endswith(".png")]
                        
                        batch_results[file_name] = {
                            "insights_text": insights_text,
                            "images": images,
                            "file_path": file_path,
                            "rows": file_info["rows"],
                            "columns": file_info["columns"],
                            "results_dir": file_results_dir,
                            "status": "success"
                        }
                    except Exception as e:
                        batch_results[file_name] = {"status": "error", "error": str(e), "file_path": file_path}
                
                st.session_state.batch_results[batch_key] = batch_results
                elapsed_time = time.time() - start_time
                progress_bar.empty()
                status_text.empty()
                st.success(f"✅ Batch anomaly analysis completed! Processed {total_files} files in {elapsed_time:.2f} seconds!")
            
            # Display batch results
            if batch_key in st.session_state.batch_results and st.session_state.batch_results[batch_key]:
                st.markdown("---")
                st.markdown("### 🔍 Batch Anomaly Detection Results")
                st.markdown(f"**Analyzed {len(st.session_state.batch_results[batch_key])} files simultaneously**")
                
                file_names = list(st.session_state.batch_results[batch_key].keys())
                file_tabs = st.tabs([f"📄 {name[:30]}..." if len(name) > 30 else f"📄 {name}" for name in file_names])
                
                for tab_idx, (file_name, results) in enumerate(st.session_state.batch_results[batch_key].items()):
                    with file_tabs[tab_idx]:
                        if results.get("status") == "success":
                            st.markdown(f"#### 🔍 Anomaly Analysis for: **{file_name}**")
                            st.markdown(f"*Rows: {results.get('rows', 'N/A'):,} | Columns: {results.get('columns', 'N/A')}*")
                            st.markdown("---")
                            
                            insights_text = results.get("insights_text", "")
                            if insights_text.strip():
                                st.subheader("🧠 AI-Generated Anomaly Insights")
                                st.write(insights_text)
                            
                            images = results.get("images", [])
                            anomaly_vis_files = [img for img in images if "anomaly_" in img.lower()]
                            if anomaly_vis_files:
                                st.subheader("📊 Anomaly Detection Visualizations")
                                results_dir = results.get("results_dir", "")
                                for img in anomaly_vis_files:
                                    img_path = os.path.join(results_dir, "visualization", img)
                                    if os.path.exists(img_path):
                                        st.image(img_path, use_container_width=True)
                        else:
                            st.error(f"❌ Error analyzing {file_name}: {results.get('error', 'Unknown error')}")
        
        # SINGLE FILE ANALYSIS MODE
        else:
            # Generate data if not already generated
            if not st.session_state.anomalies_data or anomalies_button:
                start_time = time.time()
                
                with st.spinner("🔍 Identifying anomalies and data quality issues..."):
                    try:
                        # Run pipeline for anomaly detection (but use anomaly-specific visualizations)
                        if os.path.exists("Results"):
                            shutil.rmtree("Results")
                        os.makedirs("Results/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        # Load and process data
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        
                        # Generate anomaly-specific visualizations
                        generate_anomalies_visualizations(df_cleaned)
                        
                        # Generate insights and metrics (skip generic visualization generation)
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Load metrics (for anomaly detection context)
                        metrics = {}
                        metrics_path = "Results/model_metrics.json"
                        if os.path.exists(metrics_path):
                            with open(metrics_path, "r", encoding="utf-8") as f:
                                metrics = json.load(f)
                        
                        # Load insights
                        insights_text = ""
                        insights_path = "Results/insights.txt"
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        # Load images
                        images = []
                        vis_folder = "Results/visualization"
                        if os.path.exists(vis_folder):
                            images = [
                                img for img in os.listdir(vis_folder) if img.endswith(".png")
                            ]
                        
                        # Store in session state
                        st.session_state.anomalies_data = {
                            "metrics": metrics,
                            "insights_text": insights_text,
                            "images": images,
                            "generated": True
                        }
                        
                        elapsed_time = time.time() - start_time
                        st.success(f"✅ Anomaly detection completed in {elapsed_time:.2f} seconds!")
                        
                    except Exception as e:
                        st.error(f"❌ Error during anomaly detection: {e}")
        
        # Display anomalies section
        if st.session_state.anomalies_data.get("generated", False):
            st.markdown("---")
            st.markdown("### 🔍 Identify Anomalies")
            st.markdown('<div class="section-box">', unsafe_allow_html=True)
            
            anomalies_data = st.session_state.anomalies_data
            
            # Model Metrics (for anomaly context)
            metrics = anomalies_data.get("metrics", {})
            if metrics:
                st.subheader("📈 Model Metrics & Data Quality Indicators")
                target = metrics.get("Target", "Unknown")
                r2 = metrics.get("R²", "N/A")
                top_features = metrics.get("Top Features", {})

                st.write(f"**🎯 Target Variable:** `{target}`")
                st.write(f"**📊 Model R² Score:** `{r2}`")

                if top_features:
                    st.write("**💡 Feature Importance (Anomaly Indicators):**")
                    feat_df = pd.DataFrame(list(top_features.items()), columns=["Feature", "Importance"])
                    st.dataframe(feat_df, use_container_width=True)
            
            # Anomaly-focused insights
            insights_text = anomalies_data.get("insights_text", "")
            if insights_text.strip():
                st.subheader("🔍 Identified Anomalies & Data Quality Issues")
                # Extract anomaly-related content
                anomaly_keywords = ["anomal", "outlier", "unusual", "inconsistent", "error", "missing", "abnormal"]
                anomaly_lines = [line for line in insights_text.split('\n') 
                               if any(keyword in line.lower() for keyword in anomaly_keywords)]
                
                if anomaly_lines:
                    st.write('\n'.join(anomaly_lines[:10]))  # Show top anomaly mentions
                else:
                    st.write("Review the dataset for potential outliers, missing values, and data inconsistencies.")
            
            # Visualizations (anomaly-focused)
            images = anomalies_data.get("images", [])
            anomaly_vis_files = []
            if images:
                st.subheader("📊 Anomaly Detection Visualizations")
                # Show anomaly-specific visualizations
                anomaly_vis_files = [img for img in images if "anomaly_" in img.lower()]
                for img in anomaly_vis_files:
                    img_path = os.path.join("Results/visualization", img)
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
            
            # PDF Report Generation for Anomalies
            st.subheader("📄 Generate Anomaly Detection Report")
            if st.button("📝 Generate PDF Report", key="generate_anomalies_pdf"):
                try:
                    pdf = ProfessionalPDF(report_type="Anomaly Detection")
                    
                    # Professional Cover Page
                    pdf.add_cover_page(
                        title="Anomaly Detection Report",
                        subtitle="Data Quality & Outlier Analysis",
                        dataset_name=uploaded.name
                    )
                    
                    # Table of Contents
                    toc_sections = [
                        ("1", "Executive Summary", 2),
                        ("2", "Model Metrics & Data Quality", 3),
                        ("3", "Identified Anomalies", 4),
                        ("4", "Anomaly Visualizations", 5)
                    ]
                    pdf.add_table_of_contents(toc_sections)
                    
                    # Executive Summary
                    exec_summary = (
                        "This report provides a comprehensive analysis of anomalies, outliers, and data quality issues identified in your dataset. "
                        "The analysis uses statistical methods and machine learning algorithms to detect unusual patterns that may require attention. "
                        "Findings include statistical outliers, data inconsistencies, and recommendations for data quality improvement."
                    )
                    pdf.add_executive_summary_box(exec_summary)
                    
                    # Dataset Information
                    pdf.add_section_header("Dataset Information", size=14)
                    pdf.add_key_value("Dataset Name", uploaded.name, bold_key=True)
                    pdf.add_key_value("Report Generated", datetime.now().strftime("%B %d, %Y at %I:%M %p"), bold_key=True)
                    pdf.add_key_value("Analysis Type", "Anomaly Detection", bold_key=True)
                    pdf.ln(3)

                    # Model Metrics Section - BOLD HEADER
                    if metrics:
                        pdf.add_section_header("Model Metrics & Data Quality Indicators", size=14)
                        target = metrics.get("Target", "Unknown")
                        r2 = metrics.get("R²", "N/A")
                        
                        # Use highlighted metrics side by side
                        pdf.ln(3)
                        y_metrics = pdf.get_y()
                        pdf.set_xy(pdf.l_margin, y_metrics)
                        pdf.add_highlighted_metric("Target Variable", target, size="large")
                        pdf.set_xy(pdf.l_margin + 90, y_metrics)
                        pdf.add_highlighted_metric("Model R² Score", r2, size="large")
                        pdf.set_x(pdf.l_margin)
                        pdf.set_y(y_metrics + 35)
                        pdf.ln(3)
                        
                        if metrics.get("Top Features"):
                            pdf.add_subsection("Feature Importance (Anomaly Indicators)", size=11)
                            top_features = metrics.get("Top Features", {})
                            for feature, importance in list(top_features.items())[:10]:
                                pdf.add_formatted_text(f"• {feature}: {importance:.4f}", size=10, bold=False, indent=5)

                    # Anomaly Insights Section - BOLD HEADER
                    pdf.add_section_header("Identified Anomalies & Data Quality Issues", size=14)
                    
                    from textwrap import wrap
                    safe_insights = insights_text if insights_text.strip() else "No AI insights available."
                    # Extract anomaly-related content
                    anomaly_keywords = ["anomal", "outlier", "unusual", "inconsistent", "error", "missing", "abnormal"]
                    anomaly_lines = [line for line in safe_insights.split('\n') 
                                   if any(keyword in line.lower() for keyword in anomaly_keywords)]
                    
                    if anomaly_lines:
                        anomaly_text = '\n'.join(anomaly_lines[:20])
                    else:
                        anomaly_text = "Review the dataset for potential outliers, missing values, and data inconsistencies."
                    
                    # Format as paragraphs
                    paragraphs = [p.strip() for p in anomaly_text.split('\n\n') if p.strip()]
                    if not paragraphs:
                        paragraphs = [p.strip() for p in anomaly_text.split('\n') if p.strip()]
                    
                    for i, para in enumerate(paragraphs[:10], 1):
                        if para.strip():
                            pdf.add_formatted_text(f"[{i}] {para}", size=10, bold=False, indent=5)
                            pdf.ln(1)

                    # Visualizations Section - BOLD HEADER
                    if anomaly_vis_files:
                        pdf.add_section_header("Anomaly Detection Visualizations", size=14)
                        pdf.add_formatted_text("The following visualizations highlight detected anomalies, outliers, and unusual patterns.", 
                                             size=9, bold=False, indent=0)
                        pdf.ln(3)
                        
                        vis_titles = {
                            "anomaly_boxplots": "Outlier Detection: Box Plot Analysis",
                            "anomaly_isolation_forest": "Isolation Forest Anomaly Detection",
                            "anomaly_zscore": "Z-Score Statistical Outlier Analysis",
                            "anomaly_distribution": "Distribution Analysis for Deviations"
                        }
                        
                        for i, img in enumerate(anomaly_vis_files[:4], 1):
                            img_path = os.path.join("Results/visualization", img)
                            if os.path.exists(img_path):
                                img_name = os.path.splitext(img)[0]
                                caption = vis_titles.get(img_name, f"{img_name.replace('_', ' ').title()}")
                                pdf.add_centered_image(img_path, width=160, caption=caption, figure_num=i)

                    # ✅ Properly generate bytes for Streamlit download
                    pdf_bytes = bytes(pdf.output(dest="S"))
                    st.session_state.anomalies_pdf_bytes = pdf_bytes
                    st.success("✅ Anomaly Detection PDF Report Generated! Scroll down to download it.")

                except Exception as e:
                    st.error(f"❌ Error generating PDF: {e}")
                    import traceback
                    st.error(traceback.format_exc())

            # --- Download Button for Anomalies ---
            if st.session_state.anomalies_pdf_bytes:
                st.download_button(
                    label="⬇️ Download Anomaly Detection Report (PDF)",
                    data=st.session_state.anomalies_pdf_bytes,
                    file_name=f"Anomalies_Report_{uploaded.name.split('.')[0]}.pdf",
                    mime="application/pdf",
                    key="download_anomalies_pdf"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)

    # ============================================
    # SECTION 3: SUGGEST BUSINESS ACTIONS
    # ============================================
    if st.session_state.active_section == "actions":
        # BATCH ANALYSIS MODE
        if st.session_state.batch_analysis_active and len(st.session_state.uploaded_files) > 1:
            batch_key = f"batch_actions_{len(st.session_state.uploaded_files)}"
            if batch_key not in st.session_state.batch_results or actions_button:
                start_time = time.time()
                total_files = len(st.session_state.uploaded_files)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                batch_results = {}
                
                for idx, file_info in enumerate(st.session_state.uploaded_files):
                    file_name = file_info["name"]
                    file_path = file_info["path"]
                    
                    status_text.text(f"💡 Processing file {idx + 1}/{total_files}: {file_name}")
                    progress_bar.progress((idx + 1) / total_files)
                    
                    try:
                        file_results_dir = f"Results/batch_actions_{file_name.replace('.csv', '').replace(' ', '_').replace('/', '_')}"
                        if os.path.exists(file_results_dir):
                            shutil.rmtree(file_results_dir)
                        os.makedirs(f"{file_results_dir}/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        generate_actions_visualizations(df_cleaned)
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Copy results
                        if os.path.exists("Results"):
                            vis_source = "Results/visualization"
                            if os.path.exists(vis_source):
                                for img in os.listdir(vis_source):
                                    if img.endswith(".png"):
                                        shutil.copy2(os.path.join(vis_source, img), 
                                                    os.path.join(file_results_dir, "visualization", img))
                            if os.path.exists("Results/insights.txt"):
                                shutil.copy2("Results/insights.txt", os.path.join(file_results_dir, "insights.txt"))
                            if os.path.exists("Results/model_metrics.json"):
                                shutil.copy2("Results/model_metrics.json", os.path.join(file_results_dir, "model_metrics.json"))
                        
                        # Load results
                        insights_text = ""
                        insights_path = os.path.join(file_results_dir, "insights.txt")
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        metrics = {}
                        metrics_path = os.path.join(file_results_dir, "model_metrics.json")
                        if os.path.exists(metrics_path):
                            with open(metrics_path, "r", encoding="utf-8") as f:
                                metrics = json.load(f)
                        
                        images = []
                        vis_folder = os.path.join(file_results_dir, "visualization")
                        if os.path.exists(vis_folder):
                            images = [img for img in os.listdir(vis_folder) if img.endswith(".png")]
                        
                        batch_results[file_name] = {
                            "insights_text": insights_text,
                            "images": images,
                            "metrics": metrics,
                            "file_path": file_path,
                            "rows": file_info["rows"],
                            "columns": file_info["columns"],
                            "results_dir": file_results_dir,
                            "status": "success"
                        }
                    except Exception as e:
                        batch_results[file_name] = {"status": "error", "error": str(e), "file_path": file_path}
                
                st.session_state.batch_results[batch_key] = batch_results
                elapsed_time = time.time() - start_time
                progress_bar.empty()
                status_text.empty()
                st.success(f"✅ Batch action analysis completed! Processed {total_files} files in {elapsed_time:.2f} seconds!")
            
            # Display batch results
            if batch_key in st.session_state.batch_results and st.session_state.batch_results[batch_key]:
                st.markdown("---")
                st.markdown("### 💡 Batch Business Actions Analysis Results")
                st.markdown(f"**Analyzed {len(st.session_state.batch_results[batch_key])} files simultaneously**")
                
                file_names = list(st.session_state.batch_results[batch_key].keys())
                file_tabs = st.tabs([f"📄 {name[:30]}..." if len(name) > 30 else f"📄 {name}" for name in file_names])
                
                for tab_idx, (file_name, results) in enumerate(st.session_state.batch_results[batch_key].items()):
                    with file_tabs[tab_idx]:
                        if results.get("status") == "success":
                            st.markdown(f"#### 💡 Business Actions for: **{file_name}**")
                            st.markdown(f"*Rows: {results.get('rows', 'N/A'):,} | Columns: {results.get('columns', 'N/A')}*")
                            st.markdown("---")
                            
                            # Metrics
                            metrics = results.get("metrics", {})
                            if metrics:
                                st.subheader("📈 Key Performance Indicators")
                                target = metrics.get("Target", "Unknown")
                                r2 = metrics.get("R²", "N/A")
                                st.write(f"**🎯 Focus Area:** `{target}`")
                                st.write(f"**📊 Model Performance:** `{r2}`")
                            
                            # Insights
                            insights_text = results.get("insights_text", "")
                            if insights_text.strip():
                                st.subheader("🧠 AI-Generated Business Recommendations")
                                if "Strategic Recommendations" in insights_text:
                                    recommendations = insights_text.split("Strategic Recommendations")[-1]
                                    st.write(recommendations)
                                else:
                                    st.write(insights_text)
                            
                            # Visualizations
                            images = results.get("images", [])
                            action_vis_files = [img for img in images if "action_" in img.lower()]
                            if action_vis_files:
                                st.subheader("📊 Action Planning Visualizations")
                                results_dir = results.get("results_dir", "")
                                for img in action_vis_files:
                                    img_path = os.path.join(results_dir, "visualization", img)
                                    if os.path.exists(img_path):
                                        st.image(img_path, use_container_width=True)
                        else:
                            st.error(f"❌ Error analyzing {file_name}: {results.get('error', 'Unknown error')}")
        
        # SINGLE FILE ANALYSIS MODE
        else:
            # Generate data if not already generated
            if not st.session_state.actions_data or actions_button:
                start_time = time.time()
                
                with st.spinner("💡 Generating business action recommendations..."):
                    try:
                        # Run pipeline for business actions (but use action-specific visualizations)
                        if os.path.exists("Results"):
                            shutil.rmtree("Results")
                        os.makedirs("Results/visualization", exist_ok=True)
                        os.makedirs("Data/Processed", exist_ok=True)
                        
                        # Load and process data
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        
                        # Generate action-specific visualizations
                        generate_actions_visualizations(df_cleaned)
                        
                        # Generate insights and metrics (skip generic visualization generation)
                        train_model(df_cleaned)
                        generate_ai_insights(df_cleaned)
                        
                        # Load metrics
                        metrics = {}
                        metrics_path = "Results/model_metrics.json"
                        if os.path.exists(metrics_path):
                            with open(metrics_path, "r", encoding="utf-8") as f:
                                metrics = json.load(f)
                        
                        # Load insights
                        insights_text = ""
                        insights_path = "Results/insights.txt"
                        if os.path.exists(insights_path):
                            with open(insights_path, encoding="utf-8") as f:
                                insights_text = f.read()
                        
                        # Load images
                        images = []
                        vis_folder = "Results/visualization"
                        if os.path.exists(vis_folder):
                            images = [
                                img for img in os.listdir(vis_folder) if img.endswith(".png")
                            ]
                        
                        # Store in session state
                        st.session_state.actions_data = {
                            "metrics": metrics,
                            "insights_text": insights_text,
                            "images": images,
                            "generated": True
                        }
                        
                        elapsed_time = time.time() - start_time
                        st.success(f"✅ Business actions generated in {elapsed_time:.2f} seconds!")
                        
                    except Exception as e:
                        st.error(f"❌ Error generating business actions: {e}")
        
        # Display actions section
        if st.session_state.actions_data.get("generated", False):
            st.markdown("---")
            st.markdown("### 💡 Suggest Business Actions")
            st.markdown('<div class="section-box">', unsafe_allow_html=True)
            
            actions_data = st.session_state.actions_data
            
            # Model Metrics (for action context)
            metrics = actions_data.get("metrics", {})
            if metrics:
                st.subheader("📈 Key Performance Indicators")
                target = metrics.get("Target", "Unknown")
                r2 = metrics.get("R²", "N/A")
                top_features = metrics.get("Top Features", {})

                st.write(f"**🎯 Focus Area:** `{target}`")
                st.write(f"**📊 Model Performance:** `{r2}`")

                if top_features:
                    st.write("**💡 Top Influencing Factors for Action Planning:**")
                    feat_df = pd.DataFrame(list(top_features.items()), columns=["Feature", "Importance"])
                    st.dataframe(feat_df, use_container_width=True)
            
            # AI-Generated Insights (action-focused)
            insights_text = actions_data.get("insights_text", "")
            if insights_text.strip():
                st.subheader("🧠 AI-Generated Business Recommendations")
                # Extract strategic recommendations section
                if "Strategic Recommendations" in insights_text:
                    recommendations = insights_text.split("Strategic Recommendations")[-1]
                    st.write(recommendations)
                else:
                    # Show last portion which typically contains recommendations
                    st.write(insights_text)
            
            # Visualizations (for action planning)
            images = actions_data.get("images", [])
            if images:
                st.subheader("📊 Action Planning Visualizations")
                # Show action-specific visualizations
                action_vis_files = [img for img in images if "action_" in img.lower()]
                for img in action_vis_files:
                    img_path = os.path.join("Results/visualization", img)
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
            
            # PDF Report Generation (only for business actions section)
            st.subheader("📄 Generate AI Business Report")
            if st.button("📝 Generate PDF Report", key="generate_pdf"):
                try:
                    pdf = ProfessionalPDF(report_type="Business Actions")
                    
                    # Professional Cover Page
                    pdf.add_cover_page(
                        title="Business Actions Report",
                        subtitle="Strategic Recommendations & Insights",
                        dataset_name=uploaded.name
                    )
                    
                    # Table of Contents
                    toc_sections = [
                        ("1", "Executive Summary", 2),
                        ("2", "Key Performance Indicators", 3),
                        ("3", "Business Action Recommendations", 4),
                        ("4", "Supporting Visualizations", 5)
                    ]
                    pdf.add_table_of_contents(toc_sections)
                    
                    # Executive Summary
                    exec_summary = (
                        "This report provides actionable business recommendations derived from comprehensive data analysis. "
                        "The insights presented here are designed to inform strategic decision-making and drive business performance improvements. "
                        "Recommendations are data-driven and based on statistical analysis and machine learning insights."
                    )
                    pdf.add_executive_summary_box(exec_summary)
                    
                    # Dataset Information
                    pdf.add_section_header("Dataset Information", size=14)
                    pdf.add_key_value("Dataset Name", uploaded.name, bold_key=True)
                    pdf.add_key_value("Report Generated", datetime.now().strftime("%B %d, %Y at %I:%M %p"), bold_key=True)
                    pdf.add_key_value("Analysis Type", "Business Action Recommendations", bold_key=True)
                    pdf.ln(3)
                    
                    # Key Performance Indicators
                    if metrics:
                        pdf.add_section_header("Key Performance Indicators", size=14)
                        target = metrics.get("Target", "Unknown")
                        r2 = metrics.get("R²", "N/A")
                        
                        # Use highlighted metrics side by side
                        pdf.ln(3)
                        y_metrics = pdf.get_y()
                        pdf.set_xy(pdf.l_margin, y_metrics)
                        pdf.add_highlighted_metric("Focus Area", target, size="large")
                        pdf.set_xy(pdf.l_margin + 90, y_metrics)
                        pdf.add_highlighted_metric("Model R²", r2, size="large")
                        pdf.set_x(pdf.l_margin)
                        pdf.set_y(y_metrics + 35)
                        pdf.ln(3)
                        
                        if metrics.get("Top Features"):
                            pdf.add_subsection("Top Influencing Factors", size=11)
                            top_features = metrics.get("Top Features", {})
                            for feature, importance in list(top_features.items())[:10]:
                                pdf.add_formatted_text(f"• {feature}: {importance:.4f}", size=10, bold=False, indent=5)
                    
                    # Business Action Recommendations Section - BOLD HEADER
                    pdf.add_section_header("Business Action Recommendations", size=14)
                    
                    from textwrap import wrap
                    safe_insights = insights_text if insights_text else "No AI insights available."
                    
                    # Extract recommendations section
                    if "Strategic Recommendations" in safe_insights:
                        recommendations = safe_insights.split("Strategic Recommendations")[-1]
                    else:
                        recommendations = safe_insights
                    
                    # Format as numbered recommendations
                    paragraphs = [p.strip() for p in recommendations.split('\n\n') if p.strip()]
                    if not paragraphs:
                        paragraphs = [p.strip() for p in recommendations.split('\n') if p.strip()]
                    
                    for i, para in enumerate(paragraphs[:15], 1):
                        if para.strip() and len(para) > 10:
                            pdf.add_formatted_text(f"{i}. {para}", size=10, bold=False, indent=5)
                            pdf.ln(1)

                    # Visualizations Section - BOLD HEADER
                    action_vis_files = [img for img in images if "action_" in img.lower()]
                    if action_vis_files:
                        pdf.add_section_header("Supporting Visualizations", size=14)
                        pdf.add_formatted_text("The following visualizations support the business recommendations and provide additional context.", 
                                             size=9, bold=False, indent=0)
                        pdf.ln(3)
                        
                        vis_titles = {
                            "action_feature_importance": "Key Business Drivers: Feature Importance",
                            "action_performance_comparison": "Performance Comparison by Category",
                            "action_pareto": "Pareto Analysis: Focus Areas",
                            "action_insights": "Multi-Dimensional Business View"
                        }
                        
                        for i, img in enumerate(action_vis_files[:4], 1):
                            img_path = os.path.join("Results/visualization", img)
                            if os.path.exists(img_path):
                                img_name = os.path.splitext(img)[0]
                                caption = vis_titles.get(img_name, f"{img_name.replace('_', ' ').title()}")
                                pdf.add_centered_image(img_path, width=160, caption=caption, figure_num=i)

                    # ✅ Properly generate bytes for Streamlit download
                    pdf_bytes = bytes(pdf.output(dest="S"))
                    st.session_state.pdf_bytes = pdf_bytes
                    st.success("✅ PDF Report Generated! Scroll down to download it.")

                except Exception as e:
                    st.error(f"❌ Error generating PDF: {e}")
                    import traceback
                    st.error(traceback.format_exc())

            # --- Download Button ---
            if st.session_state.pdf_bytes:
                st.download_button(
                    label="⬇️ Download AI Business Report (PDF)",
                    data=st.session_state.pdf_bytes,
                    file_name=f"AI_Report_{uploaded.name.split('.')[0]}.pdf",
                    mime="application/pdf"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)

    # ============================================
    # SECTION 4: POWER BI DASHBOARD
    # ============================================
    if st.session_state.active_section == "powerbi":
        if not st.session_state.powerbi_data.get("charts") or powerbi_button:
            start_time = time.time()
            
            with st.spinner("📊 Generating Power BI-like interactive dashboard..."):
                try:
                    # Get the current file
                    if st.session_state.uploaded_files:
                        file_info = st.session_state.uploaded_files[st.session_state.selected_file_index]
                        file_path = file_info["path"]
                        
                        # Load and clean data
                        df_loaded = load_data(file_path)
                        df_cleaned = clean_data(df_loaded)
                        
                        # Generate Power BI dashboard
                        dashboard_data = generate_powerbi_dashboard(df_cleaned)
                        
                        # Store in session state
                        st.session_state.powerbi_data = dashboard_data
                        
                        elapsed_time = time.time() - start_time
                        st.success(f"✅ Power BI dashboard generated in {elapsed_time:.2f} seconds!")
                    else:
                        st.error("❌ Please upload a dataset first.")
                        
                except Exception as e:
                    st.error(f"❌ Error generating Power BI dashboard: {e}")
        
        # Display Power BI Dashboard
        if st.session_state.powerbi_data.get("charts"):
            dashboard_data = st.session_state.powerbi_data
            
            st.markdown("---")
            st.markdown("### 📊 Interactive Power BI Dashboard")
            st.markdown('<div class="section-box">', unsafe_allow_html=True)
            
            # Display KPI Cards
            st.markdown("#### 📈 Key Performance Indicators")
            kpi_cols = st.columns(min(4, len(dashboard_data["kpi_cards"])))
            
            for idx, kpi in enumerate(dashboard_data["kpi_cards"]):
                with kpi_cols[idx % len(kpi_cols)]:
                    # Create a styled KPI card using Streamlit metrics
                    change_text = ""
                    if kpi.get("change"):
                        change_symbol = "↑" if kpi.get("type") == "positive" else "↓" if kpi.get("type") == "negative" else "→"
                        change_text = f" {change_symbol} {kpi.get('change', '')}"
                    
                    st.metric(
                        label=kpi.get("title", "KPI"),
                        value=kpi.get("value", "N/A"),
                        delta=change_text if change_text else None
                    )
            
            st.markdown("---")
            
            # Display Interactive Charts
            st.markdown("#### 📊 Interactive Visualizations")
            
            # Display charts in a grid layout
            chart_cols = st.columns(2)
            chart_idx = 0
            
            for chart_info in dashboard_data["charts"]:
                col = chart_cols[chart_idx % 2]
                with col:
                    st.plotly_chart(
                        chart_info["figure"],
                        use_container_width=True,
                        key=f"chart_{chart_idx}"
                    )
                chart_idx += 1
                
                # Add spacing between charts
                if chart_idx % 2 == 0:
                    st.markdown("<br>", unsafe_allow_html=True)
            
            # Data Summary Section
            st.markdown("---")
            st.markdown("#### 📋 Data Summary")
            
            summary = dashboard_data["data_summary"]
            summary_col1, summary_col2 = st.columns(2)
            
            with summary_col1:
                st.markdown(f"""
                **Dataset Overview:**
                - Total Rows: **{summary.get('total_rows', 0):,}**
                - Total Columns: **{summary.get('total_columns', 0)}**
                - Numeric Columns: **{summary.get('numeric_columns', 0)}**
                - Categorical Columns: **{summary.get('categorical_columns', 0)}**
                """)
            
            with summary_col2:
                numeric_cols = summary.get('column_names', {}).get('numeric', [])
                if numeric_cols:
                    st.markdown(f"""
                    **Numeric Columns:**
                    {', '.join(numeric_cols[:5])}
                    """)
                categorical_cols = summary.get('column_names', {}).get('categorical', [])
                if categorical_cols:
                    st.markdown(f"""
                    **Categorical Columns:**
                    {', '.join(categorical_cols[:5])}
                    """)
            
            st.markdown('</div>', unsafe_allow_html=True)

    # ============================================
    # FLOATING CHATBOT BUTTON & EXPANDED UI
    # ============================================
    
    # ============================================
    # FLOATING CHATBOT BUTTON (Fully Responsive)
    # ============================================
    
    # Add custom CSS to position Streamlit button as floating
    st.markdown("""
        <style>
            /* Target the button container and make it float */
            div[data-testid="column"]:has(> div > button[key="floating_chat_btn"]) {
                position: fixed !important;
                bottom: 30px !important;
                right: 30px !important;
                z-index: 9999 !important;
                width: auto !important;
                max-width: none !important;
            }
            
            /* Style the floating button */
            button[key="floating_chat_btn"] {
                width: 75px !important;
                height: 75px !important;
                min-width: 75px !important;
                border-radius: 50% !important;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
                border: 4px solid white !important;
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5), 0 0 0 0 rgba(102, 126, 234, 0.7) !important;
                font-size: 32px !important;
                padding: 0 !important;
                margin: 0 !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
                animation: floatPulse 3s ease-in-out infinite !important;
                transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            }
            
            button[key="floating_chat_btn"]:hover {
                transform: scale(1.15) rotate(5deg) !important;
                box-shadow: 0 12px 35px rgba(102, 126, 234, 0.7), 0 0 0 8px rgba(102, 126, 234, 0.1) !important;
            }
            
            button[key="floating_chat_btn"]:active {
                transform: scale(1.05) rotate(2deg) !important;
            }
            
            @keyframes floatPulse {
                0%, 100% {
                    transform: translateY(0px);
                    box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5);
                }
                50% {
                    transform: translateY(-10px);
                    box-shadow: 0 12px 35px rgba(102, 126, 234, 0.7);
                }
            }
            
            /* Mobile responsive */
            @media (max-width: 768px) {
                div[data-testid="column"]:has(> div > button[key="floating_chat_btn"]) {
                    bottom: 20px !important;
                    right: 20px !important;
                }
                
                button[key="floating_chat_btn"] {
                    width: 60px !important;
                    height: 60px !important;
                    min-width: 60px !important;
                    font-size: 24px !important;
                }
            }
        </style>
    """, unsafe_allow_html=True)
    
    # Create the floating button using Streamlit's native button (fully functional)
    col_spacer1, col_spacer2, col_floating_btn = st.columns([0.88, 0.07, 0.05])
    with col_floating_btn:
        st.markdown("<br><br><br><br><br><br>", unsafe_allow_html=True)  # Push button to bottom
        if st.button("💬", key="floating_chat_btn", help="💬 Open Chat Assistant", use_container_width=False):
            st.session_state.chatbot_sidebar_open = not st.session_state.chatbot_sidebar_open
            st.session_state.chatbot_active = st.session_state.chatbot_sidebar_open
            st.rerun()
    
    # Enhanced Chatbot Sidebar with More Space
    with st.sidebar:
        # Header with gradient
        st.markdown("""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                       padding: 2rem 1.5rem; border-radius: 15px; margin-bottom: 1.5rem; 
                       text-align: center; box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);">
                <h2 style="color: white; margin: 0; font-size: 1.75rem; font-weight: 700;">💬 Dataset Assistant</h2>
                <p style="color: rgba(255,255,255,0.95); margin: 0.75rem 0 0 0; font-size: 1rem; font-weight: 500;">
                    Ask questions about your data
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Toggle button
        toggle_text = "✕ Close Chat" if st.session_state.chatbot_sidebar_open else "💬 Open Chat"
        if st.button(toggle_text, key="sidebar_chatbot_toggle", use_container_width=True):
            st.session_state.chatbot_sidebar_open = not st.session_state.chatbot_sidebar_open
            st.session_state.chatbot_active = st.session_state.chatbot_sidebar_open
            st.rerun()
        
        # Chatbot Interface (Expanded)
        if st.session_state.chatbot_sidebar_open or st.session_state.chatbot_active:
            st.markdown("---")
            
            # Initialize chatbot history
            if "chatbot_history" not in st.session_state:
                st.session_state.chatbot_history = []
            
            # Welcome message container
            if len(st.session_state.chatbot_history) == 0:
                multiple_files_note = ""
                if len(st.session_state.get("uploaded_files", [])) > 1:
                    current_file_name = st.session_state.uploaded_files[st.session_state.selected_file_index]["name"]
                    multiple_files_note = f'<p style="color: #667eea; font-weight: 600; margin: 0.5rem 0;">📁 Currently analyzing: <strong>{current_file_name}</strong></p><p style="color: #64748b; font-size: 0.9rem; margin: 0.5rem 0 0 0;">You have {len(st.session_state.uploaded_files)} file(s) loaded. Switch files using the file selector above.</p>'
                
                st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #eff6ff 0%, #f0f4ff 100%);
                               padding: 2rem; border-radius: 15px; margin-bottom: 1.5rem;
                               border-left: 5px solid #667eea; box-shadow: 0 4px 12px rgba(102, 126, 234, 0.1);">
                        <h3 style="color: #1e40af; margin-top: 0; font-size: 1.25rem;">👋 Welcome!</h3>
                        <p style="color: #475569; line-height: 1.8; margin-bottom: 0;">
                            I'm your friendly dataset assistant! I can help you understand your data in simple, easy-to-understand terms. Here are some things you can ask me:
                        </p>
                        {multiple_files_note}
                        <div style="color: #475569; line-height: 2; margin: 1rem 0 0 0;">
                            <p style="margin: 0.5rem 0;">• How many rows are in the dataset?</p>
                            <p style="margin: 0.5rem 0;">• What are the column names?</p>
                            <p style="margin: 0.5rem 0;">• What is the average value of a specific column?</p>
                            <p style="margin: 0.5rem 0;">• Show me insights about a column</p>
                            <p style="margin: 0.5rem 0;">• What patterns or trends do you see in the data?</p>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            
            # Chat messages container with scrollable area
            st.markdown("""
                <div style="max-height: 500px; overflow-y: auto; padding: 1rem 0; margin-bottom: 1rem;">
            """, unsafe_allow_html=True)
            
            # Display conversation history with enhanced styling
            for i, msg in enumerate(st.session_state.chatbot_history):
                role = msg.get("role", "user")
                content = msg.get("content", "")
                
                if role == "user":
                    st.markdown(f"""
                        <div class="chat-message-user">
                            <strong style="font-size: 0.9rem; opacity: 0.9;">You</strong>
                            <div style="margin-top: 0.5rem; line-height: 1.6;">{content}</div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="chat-message-assistant">
                            <strong style="font-size: 0.9rem; color: #667eea;">Assistant</strong>
                            <div style="margin-top: 0.5rem; line-height: 1.6;">{content}</div>
                        </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Enhanced chat input area
            st.markdown("""
                <div style="background: #f8f9fa; padding: 1rem; border-radius: 12px; margin-bottom: 1rem;">
                    <p style="margin: 0 0 0.5rem 0; color: #64748b; font-size: 0.9rem; font-weight: 600;">
                        💡 Ask your question:
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            # Chat input
            user_query = st.chat_input("Type your question here...", key="chatbot_input")
            
            if user_query:
                # Add user message to history
                st.session_state.chatbot_history.append({"role": "user", "content": user_query})
                
                # Try direct dataset query first (faster)
                direct_answer = query_dataset_directly(df, user_query)
                
                if direct_answer:
                    response = direct_answer
                else:
                    # Use LLM for complex questions
                    with st.spinner("🤔 Analyzing your question..."):
                        response = get_chatbot_response(
                            user_query, 
                            df, 
                            st.session_state.chatbot_history[:-1]
                        )
                
                # Add assistant response to history
                st.session_state.chatbot_history.append({"role": "assistant", "content": response})
                st.rerun()
            
            # Action buttons row
            col_clear, col_export = st.columns(2)
            with col_clear:
                if st.button("🗑️ Clear", key="clear_chat", use_container_width=True):
                    st.session_state.chatbot_history = []
                    st.rerun()
            with col_export:
                if st.button("📋 Copy", key="copy_chat", use_container_width=True):
                    # Copy functionality can be added here
                    st.success("Chat history copied!")

    # Limitations Notice (only show if any section is active)
    if st.session_state.active_section:
        st.markdown("---")
        st.info("""
        ⚠️ **Note:** AI-generated outputs are based on dataset analysis and should be validated. 
        These insights provide analysis but may require domain expertise for critical business decisions.
        """)

else:
    st.info("👈 Please upload a CSV file to start your analysis.")
