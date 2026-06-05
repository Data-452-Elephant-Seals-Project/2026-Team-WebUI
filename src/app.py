import base64
import csv
import io
import math
import os
import tempfile
import requests
from datetime import datetime

from flask import Flask, Response, render_template_string, request
from PIL import Image
from roboflow import Roboflow

from process import process_cropped_image  # now returns base, boxed, stats

app = Flask(__name__)

# Global stats table (in-memory) as a list of dictionaries
stats_table = []
# Global list for processed images (each entry is a base64 string)
processed_images = []

# Beach-specific Roboflow inference parameters
BEACH_PARAMS = {
    "AL": {"model": "14", "seal_conf_lvl": 20, "clump_conf_lvl": 40, "overlap": 20, "two-prong_threshold": 10},
    "LS": {"model": "14", "seal_conf_lvl": 20, "clump_conf_lvl": 40, "overlap": 20, "two-prong_threshold": 10},
    "LN": {"model": "16", "seal_conf_lvl": 42, "clump_conf_lvl": 74, "overlap": 18, "two-prong_threshold": float("inf")},
    "DC": {"model": "16", "seal_conf_lvl": 14, "clump_conf_lvl": 58, "overlap": 42, "two-prong_threshold": float("inf")},
}



HTML_TEMPLATE = """
<!doctype html>
<html>
    <head>
        <title>Elephant Seal Detector</title>
        
        <!-- Bootstrap CSS -->
        <link
            href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css"
            rel="stylesheet"
        />
        <!-- Bootstrap Bundle with Popper -->
        <script
            src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"
        ></script>

        <!-- Google Font: Inter -->
        <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
        rel="stylesheet"
        />

        <style>
            /* Panning wrapper */
            
            .img-wrapper {
                position: relative; 
                width: 100%; 
                overflow: visible !important; 
                display: block; 
                /*height: 700px !important; */
                /*background-color: #1a1a1a; */
            }
            
            .img-wrapper >div[style*="inline-block"] {
                
                /*May 3rd 2026 DISREGARD THIS*/ 
                /*position: relative;*/
                /*overflow: auto !important; */
                /*max-height: 80vh; */
                /*width: 100%; */ 
                /*padding: 20px 40px 180px 40px !important; */
                /*background-color: #1a1a1a; */ 
                /*display: block; */
                
                /*original*/
                /*position: relative; */  
                /*overflow: hidden; */ 
                /*height: 100%;  */ 
                /*width: 100%;  */ 
                /*margin-bottom: 150px; /*add extra scroll space at the bottom of the page */ 
                /* margin-top: 50px;  add space in case top of seal cut off*/
                
                
                position: relative; 
                /*overflow: auto !important; */
                overflow-y: scroll !important; 
                overflow-x: scroll !important; 
                max-height: 700px; 
                min-width: 100%; 
                width: fit-content !important; 
                /*padding-bottom: 150px !important; */
                display: inline-block;
                white-space: nowrap; 
                
            }
            
            /*.img-wrapper > div[style*="inline-block"]::-webkit-scrollbar{
                display: block !important; 
                height: 14px !important; 
            } */
            
            /*.img-wrapper > div[style*="inline-block"]::webkit-scrollbar-thumb {
                background: #555 !important; 
                border: 2px solid #222; 
                border-radius: 10px;  
            } */   
            
            .img-wrapper img {
                cursor: default;
                user-select: none;
                -webkit-user-drag: none;
                transform-origin: center center;
                will-change: transform; 
                
                
                display: block; 
                /* width: auto !important; */
                /*max-width: 100%; */
                max-width: none !important; 
                height: auto; 
                /* margin-bottom: 150px !important; */
            }   
            .img-wrapper.grabbing img {
                cursor: grabbing;
            }
            html, body {
                margin: 0;
                padding: 0;
                overflow: hidden;
                min-height: 100%;
            }
            /* Blurred background layer */
            body::before {
                content: "";
                position: fixed;
                top: 0; left: 0; right: 0; bottom: 0;
                background: url('/static/background.jpg') no-repeat center center fixed;
                background-size: cover;
                filter: blur(4px);
                transform: scale(1.1);
                transform-origin: center;
                z-index: -1;
            }
            /* Ensure the main content stays sharp */
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont,
                             'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', sans-serif;
                margin: 0;
                padding: 0;
                background: none;
                position: relative;
                z-index: 0;
                color: #fff;
            }
            
            .box-overlay{
                position: absolute; 
                background-color: transparent !important; 
                z-index: 1000; 
                pointer-events: all; 
                border: none !important;
                cursor: crosshair;     
                
                /*min-width: 20px;*/
                /*min-height: 20px;*/
                
                transition: background-color 0.2s ease; 
                
                /*ORIGINAL WITH WORKING VERSION*/
                /*display: block; /*
                
                
                display: flex !important; 
                justify-content: center; 
                
                /*width: auto !important; */                   
                overflow: visible !important;      
            }
            div.box-overlay:hover div.tooltip{
                /*border-color: #007bff;*/
                display: block !important; 
                background-color: rgba(0,123,255,0.25) !important;
                /*border: 2px solid #007bff; brighter blue border on hover*/
                z-index: 999999 !important; 
                pointer-events: all !important; 
            }
            
            div.box-overlay div.tooltip{
                /* core visibility and layering */ 
                visibility: hidden; 
                opacity: 0; 
                transition: opacity 0.2s; 
                pointer-events: none !important; 
                z-index: 10000 !important; 
                
                /*ORIGINAL WITH WORKING VERSION*/
                /*position: absolute; */
                
                
                position: absolute !important; 
                
                /*horizontal lock: centers perfectly over the seal */ 
                left: 50% !important; 
                transform: translateX(-50%) !important; 
                
                bottom: auto !important; 
                top: calc(100% + 10px) !important; 
                
                /*layout and styling*/ 
                display: flex !important; 
                flex-direction: column; 
                width: max-content !important; /*let box expand to fit the text*/ 
                min-width: 200px !important; /*dont let get TOO skinny*/  
                padding: 15px 20px !important; /*increase the internal cushion*/ 
                background-color: rgba(0,0,0,0.9) !important; /* solid Black background*/ 
                color: white; 
                border-radius: 8px;   
                border: none !important; 
                
                align-items: stretch !important; 
                white-space: nowrap !important; 
            }    
            
             
            
            /*edge case: if seal is at TOP, move tooltip BELOW the box*/
            .box-overlay.top-seal .tooltip {
                bottom: auto !important; 
                top: 115% !important; 
                transform: translateX(-50%) !important; 
            }
            
            /* edge case: far left? push it RIGHT */ 
            .box-overlay[style*= "left: 0"] .tooltip, 
            .box-overlay[style*= "left: 1"] .tooltip, 
            .box-overlay[style*= "left: 2"] .tooltip {
                left: 0 !important; 
                transform: translateX(0) !important; 
            }
            
            /*edge case: far right? put it LEFT */ 
            .box-overlay[style*="left: 9"] .tooltip, 
            .box-overlay[style*="right: 8"] .tooltip {
                left: auto !important; 
                right: 0 !important; 
                transform: translateX(0) !important; 
            }
            
            edge case: if seal is at the BOTTOM, ensure it stay ABOVE
            .box-overlay.bottom-seal .tooltip {
                bottom %120 !important;
            }
            
            horizontal edge case: if seal is far left, shift tooltip right so it does not clip 
            .box-overlay[style*="left: 0"], .box-overlay[style*="left: 1"]{
                .tooltip {
                    left: 0 important! 
                    transform: translateX(0) !important; 
                }
            }
            
            .box-overlay:hover .tooltip{
                visibility: visible !important; 
                opacity: 1 !important;   
                z-index: 1000000 !important;            
            }
            Base Position (Horizontal Safe): 
            .tooltip.is-horizontal-safe{
                left: 50% !important; 
                transform: translateX(-50%); 
            }
            
            Base Position (Vertical Safe):  
            .tooltip.is-vertical-safe{
                bottom: 110% !important /*sit ABOVE the box*/ 
            } 
            
            Near left edge: tool tip shift to right of box
            .tooltip.is-near-left{
                left: 0 !important; 
                transform: translateX(0) !important; 
            }
            
            Near right edge: tool tip shift to left of box
            .tooltip.is-near-right{
                left: auto !important; 
                right: 0 !important; 
                transform: translateX(0) !important; 
            } 
            
            tooltip near the top
            .tooltip.is-near-top{
                bottom: auto !important;
                top: 110% !important; 
            } 
            
            near bottom edge: tooltip stay ABOVE box  
            .tooltip.is-near-bottom{
            }
            
            .container {
                max-width: 1400px;
                margin: 40px 0;
                padding: 0;
                padding-bottom: 40px;
                background: transparent;
            }
            
            .image-preview-container {
                max-height: 600px; /* prevents image from being too long */
                overflow-y: scroll !important; /* Forces the scrollbar to be active */
                overflow-x: auto; 
                pointer-events: auto; /* Ensures the mouse can interact with the scrollbar */
                position: relative; 
                z-index: 10;  /* Lifts the container above the carousel's touch layer */
                background: rgba(0,0,0,0.2);        
            }
            
            .image-preview-container img {
                pointer-events: none;
                width: 100%;
                height: auto;
                display: block; 
            }
            
            .upload-card {
                display: flex; /* Makes the card a flex container */
                flex-direction: column; /* Vertical stacking */
                height: auto; /* Let the content define the overall height */
                max-height: 90vh; /* Stops the card itself from growing off the screen */
            }
            
            .controls-footer {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: auto; /* Pushes this div to the very bottom of the card */
                padding-top: 15px;
                background: rgba(0,0,0,0.05); /* Subtle distinction */
            }       
            h1, h2, h3 {
                text-align: center;
                color: #fff;
            }
            p {
                text-align: center;
                color: #fff;
            }
            .upload-section {
                text-align: center;
                margin-bottom: 20px;
            }
            .main-content {
                display: flex;
                justify-content: flex-start;
                align-items: flex-start;
                gap: 15px;
                padding:0 65px
            }
            .toggle-section {
                text-align: center;
                margin-bottom: 20px;
            }
            /* Toggle switch styling */
            .switch {
                position: relative;
                display: inline-block;
                width: 60px;
                height: 34px;
                vertical-align: middle;
            }
            .switch input {
                display: none;
            }
            .slider {
                position: absolute;
                cursor: pointer;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background-color: #ccc;
                transition: .4s;
                border-radius: 34px;
            }
            .slider:before {
                position: absolute;
                content: "";
                height: 26px;
                width: 26px;
                left: 4px;
                bottom: 4px;
                background-color: white;
                transition: .4s;
                border-radius: 50%;
            }
            input:checked + .slider {
                background-color: #2196F3;
            }
            input:checked + .slider:before {
                transform: translateX(26px);
            }
            #toggleLabel {
                font-size: 1.1em;
                margin-left: 10px;
                vertical-align: middle;
            }
            #loading-message {
                display: none;
                font-weight: bold;
                color: #fff;
                margin-top: 10px;
                text-align: center;
            }
            /* Carousel styling overrides */
            .carousel-item img {
                width: 100%;
                height: auto;
                max-height: 700px; /* adjust as needed */
                object-fit: cover;
            }
            .notice {
                color: #ddd;
                font-size: 0.9em;
                text-align: center;
            }
            table {
                width: 100%;
                min-width:1100px;
                border-collapse: collapse;
                margin-top: 30px;
            }
            th, td {
                padding: 10px;
                border: 1px solid #555;
                text-align: center;
                whitespace:nowrap;
            }
            th {
                background-color: rgba(70, 70, 70, 0.7);
                color: #fff;
            }
            .table-responsive{
                overflow-x:auto;
            }
            td.filename-col,th.filename-col{
                width: 220px;
                max-width: 220px;          
            }
            .history-panel table {
                width: 100%;
                table-layout: fixed;
            }
            .history-panel th {
                background-color: rgba(70, 70, 70, 0.7);
                color: #fff;
            }
            .history-panel td {
                color: #fff;
                border-color: rgba(255, 255, 255, 0.3);
            }
            .download-btn {
                margin: 20px auto;
                display: block;
            }
            .img-box { 
                object-fit: contain; 
                height: 100%; 
                width: 100%; 
                max-width: none !important;  
            }
            #processedCarousel.show-boxes .img-box { display: block !important; }
            #processedCarousel.show-boxes .img-no-box { display: none !important; }
            .glass-panel {
                background: rgba(255,255,255,0.05);
                backdrop-filter: blur(10px);
                border-radius: 15px;
                flex: 1 1 48%;
                margin: 10px;
            }
            .title-panel {
                display: flex;
                align-items: center;
                justify-content: center;
                width: fit-content;
                max-width: none;
                margin: 20px auto 10px auto;
                padding: 1rem 2rem;
                height: auto;
                line-height: 1.2;
                backdrop-filter: blur(10px);
                border-radius: 15px;
            }
            .carousel-panel .glass-panel {
                background: rgba(255,255,255,0.10) !important;
                backdrop-filter: blur(10px) !important;
            }
            .glass-panel.carousel-panel {
                flex: 0 0 45%;
                max-width: 45;
                max-height: calc(100vh - 180px);
            }

            .glass-panel.history-panel {
                flex: 0 0 90%;
                max-width: 100%;
                margin-right: 10px;
                max-height: calc(100vh - 180px);
            }
            .history-panel {
                flex: 1.5;
                min-width:700px;
                overflow-y: auto;
                overflow-x:auto;
            }
            .history-panel table {
                width: auto;
            }
            .history-panel table {
                width: 100%;
            }
            .history-panel th, .history-panel td {
                overflow-wrap: break-word;
            }
            .glass-btn {
                background: rgba(255,255,255,0.2);
                border: 1px solid rgba(255,255,255,0.4);
                color: #fff;
                padding: 10px 20px;
                border-radius: 8px;
                text-decoration: none;
            }
            .glass-btn:hover {
                background: rgba(255,255,255,0.3);
            }
            /* Glassy dropdown styling */
            .glass-select {
                background: rgba(255,255,255,0.2);
                border: 1px solid rgba(255,255,255,0.4);
                color: #fff;
                padding: 5px 10px;
                border-radius: 8px;
                appearance: none;
                -webkit-appearance: none;
                -moz-appearance: none;
                width: auto;
                min-width: 150px;
            }
            .glass-select option {
                background: rgba(0,0,0,0.5);
                color: #fff;
            }
            .glass-select-wrapper {
                position: relative;
                display: inline-block;
            }
            .glass-select-wrapper::after {
                content: "▼";
                position: absolute;
                top: 50%;
                right: 10px;
                transform: translateY(-50%);
                pointer-events: none;
                color: #fff;
                font-size: 0.7em;
            }
            /* Inner glass containers */
            .inner-glass-top {
                background: rgba(255,255,255, 0.05);
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 10px;
                border-radius: 12px;
                padding: 20px 20px 10px 20px; /* added extra top padding */
                margin-bottom: 20px;
            }
            .inner-glass-bottom {
                background: rgba(255,255,255,0.05);
                display: flex;
                justify-content: center;
                border-radius: 12px;
                padding: 20px;
                margin-top: 20px;
            }
            
            /* Scrollbar styling */
            .history-panel::-webkit-scrollbar {
                width: 12px;
            }

            .history-panel::-webkit-scrollbar-track {
                background: rgba(255,255,255,0.2);
                border-radius: 6px;
            }

            .history-panel::-webkit-scrollbar-thumb {
                background: rgba(255,255,255,0.6);
                border-radius: 6px;
                border: 2px solid rgba(255,255,255,0.2);
            }

            .history-panel::-webkit-scrollbar-thumb:hover {
                background: rgba(255,255,255,0.8);
            }
            
            .proportion-row{
                display: flex !important; 
                justify-content: space-between; /*push label to left, score to the right*/
                align-items: center; 
                width: 100%; 
                gap: 15px; /* ensure they dont touch if name it too long */ 
                margin-bottom: 4px; 
            }
            
            .label{
                white-space: nowrap; 
                font-weight: 600; 
                color: #fff;
            }
        </style>
        <script>
            // Global pan/zoom state
            let scale = 1;
            const minScale = 0.5;
            const maxScale = 3;
            let panX = 0, panY = 0;

            function toggleBoxes() {
                const carousel = document.getElementById('processedCarousel');
                carousel.classList.toggle('show-boxes');
                updateImageScale();
            }
            function updateImageScale() {
                // Only update the currently active carousel-item's images
                const carousel = document.getElementById('processedCarousel');
                if (!carousel) return;
                const activeItem = carousel.querySelector('.carousel-item.active');
                if (!activeItem) return;
                // Both .img-no-box and .img-box
                const imgs = activeItem.querySelectorAll('.img-no-box, .img-box');
                imgs.forEach(img => {
                    img.style.transform = `translate3d(${panX}px, ${panY}px, 0) scale(${scale})`;
                    img.style.transformOrigin = 'center center';
                });
            }
            function zoomIn() {
                if (scale < maxScale) {
                    scale = Math.min(scale + 0.1, maxScale);
                    updateImageScale();
                }
            }
            function zoomOut() {
                if (scale > minScale) {
                    scale = Math.max(scale - 0.1, minScale);
                    updateImageScale();
                }
            }
            function resetView() {
                scale = 1;
                panX = 0;
                panY = 0;
                updateImageScale();
            }
            // Update zoom when carousel slides
            document.addEventListener('DOMContentLoaded', function() {
                const fileInput = document.getElementById('imageInput');
                const preview = document.getElementById('preview');
                const dropZone = document.getElementById('dropZone');
                function updatePreview() {
                    preview.innerHTML = '';
                    Array.from(fileInput.files).forEach(file => {
                        const img = document.createElement('img');
                        img.src = URL.createObjectURL(file);
                        img.style.width = '50px';
                        img.style.height = '50px';
                        img.style.objectFit = 'cover';
                        img.className = 'rounded';
                        preview.appendChild(img);
                    });
                }
                fileInput.addEventListener('change', updatePreview);
                dropZone.addEventListener('dragover', e => {
                    e.preventDefault();
                    dropZone.classList.add('border', 'border-white');
                });
                dropZone.addEventListener('dragleave', () => {
                    dropZone.classList.remove('border', 'border-white');
                });
                dropZone.addEventListener('drop', e => {
                    e.preventDefault();
                    dropZone.classList.remove('border', 'border-white');
                    fileInput.files = e.dataTransfer.files;
                    updatePreview();
                });
                // Listen for carousel slide events to reset zoom to current scale
                const carousel = document.getElementById('processedCarousel');
                if (carousel) {
                    carousel.addEventListener('slid.bs.carousel', function() {
                        updateImageScale();
                    });
                }
            });

            // Improved Panning support
            document.addEventListener('DOMContentLoaded', () => {
              const wrappers = document.querySelectorAll('.img-wrapper');
              let isPanning = false;
              let startX = 0, startY = 0;
              let originX = 0, originY = 0;
              let img = null;

              function onMouseDown(e) {
                e.preventDefault();
                isPanning = true;
                // Select the correct visible image based on bounding-boxes toggle
                const showBoxes = document.getElementById('showBoxesCheckbox').checked;
                img = this.querySelector(showBoxes ? 'img.img-box' : 'img.img-no-box');
                startX = e.clientX;
                startY = e.clientY;
                // Get current translate values from global panX/panY
                originX = panX;
                originY = panY;
                document.body.style.cursor = 'grabbing';
              }

              function onMouseMove(e) {
                if (!isPanning || !img) return;
                e.preventDefault();
                const dx = e.clientX - startX;
                const dy = e.clientY - startY;
                panX = originX + dx;
                panY = originY + dy;
                img.style.transform = `translate3d(${panX}px, ${panY}px, 0) scale(${scale})`;
              }

              function onMouseUp(e) {
                if (!isPanning) return;
                isPanning = false;
                document.body.style.cursor = '';
              }
            
                
              wrappers.forEach(wrapper => {
                wrapper.addEventListener('mousedown', onMouseDown);
              });
              document.addEventListener('mousemove', onMouseMove);
              document.addEventListener('mouseup', onMouseUp);
            });
            
            // Initialize all [data-bs-toggle="tooltip"] elements
            document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach(el => {
                new bootstrap.Tooltip(el);
            });
        </script>
    </head>
    <body>
        <div class="container">
            <div class="glass-panel title-panel p-3 mb-4">
                <h1>Elephant Seal Detector</h1>
            </div>
            <div class="main-content d-flex justify-content-between">
                <div class="glass-panel carousel-panel p-4 mb-4">
                    <div class="inner-glass-top">
                        <form method="post" enctype="multipart/form-data" action="/process" onsubmit="showLoading()" class="d-flex align-items-center justify-content-between flex-wrap gap-3">
                            <div class="d-flex justify-content-between align-items-center w-100" style="gap: 1rem;">
                              <label for="imageInput" id="dropZone" style="cursor:pointer; display:flex; align-items:center; gap:10px;">
                                  <!-- folder icon SVG -->
                                  <svg width="24" height="24" fill="white" viewBox="0 0 24 24">
                                      <path d="M10 4H2v16h20V6H12l-2-2z"/>
                                  </svg>
                                  <div style="font-size:1.2em; color:white; display:block; line-height:1.4;">
                                    Click to Upload File
                                  </div>
                              </label>
                              <div class="d-flex align-items-center" style="gap:1.5rem;">
                                <div class="glass-select-wrapper">
                                  <label style="color:white; display:block; font-size:0.8rem;">Object Detection Beach</label>
                                  <select id="beachSelect" name="beach" class="glass-select">
                                    {% for b in beach_params.keys() %}
                                        <option value="{{ b }}" {% if b == current_beach %}selected{% endif %}>{{ b }}</option>
                                    {% endfor %}
                                  </select>
                                </div>
                                
                                <div class="glass-select-wrapper">
                                    <label style="color:white; display:block; font-size:0.8rem;">Seal Classifier Beach</label>
                                    <select id="classifierSelect" name="classifier_beach" class="glass-select">
                                    
                                        <option value="General" {% if current_classifier_beach == 'General' %}selected{% endif %}>General</option>
                                    
                                        {% for b in beach_params.keys() %}
                                            <option value="{{ b }}" {% if b == current_classifier_beach %}selected{% endif %}>{{ b }}</option>
                                        {% endfor %}
                                    </select>
                                </div>
                                
                                <button type="submit" class="glass-btn">Upload</button>
                              </div>
                              <input id="imageInput" type="file" name="image" multiple required style="display:none;">
                            </div>
                            <div id="preview" class="d-flex gap-2 mt-2"></div>
                        </form>
                    </div>
                    {% if image_data %}
                        <!-- Bootstrap Carousel (without auto-cycling) -->
                        <div id="processedCarousel" class="carousel slide mx-auto" style="max-width: 100%;">
                            <!-- Indicators -->
                            <div class="carousel-indicators">
                                {% for img in image_data %}
                                    <button type="button" data-bs-target="#processedCarousel" data-bs-slide-to="{{ loop.index0 }}"
                                        class="{% if loop.index0 == 0 %}active{% endif %}"
                                        aria-current="{% if loop.index0 == 0 %}true{% else %}false{% endif %}"
                                        aria-label="Slide {{ loop.index0 }}"></button>
                                {% endfor %}
                            </div>
                            <!-- Slides -->
                            <div class="carousel-inner">
                                {% for img in image_data %}
                                    <div class="carousel-item {% if loop.index0 == 0 %}active{% endif %}">
                                        <div class="image-preview-container">
                                           <!-- <p style="color: red;"> {{ seal_metadata|length }} individual boxes detected.</p> -->
                                            <div class="img-wrapper">
                                                <div style = "position: relative; display: inline-block;">
                                            
                                                    <img src="data:image/jpeg;base64,{{ img.no }}" class="img-no-box d-block w-100" alt="Slide">
                                                
                                                    <img src="data:image/jpeg;base64,{{ img.yes }}" class="img-box d-none w-100" alt="Slide with Boxes">
                                                
                                                    {% for box in seal_metadata%}
                                                        <div class="box-overlay {% if (box.y1/img_height)*100 < 20 %}top-seal{% endif %} {% if (box.y1/img_height)*100 > 80 %}bottom-seal{% endif %}" style="left: {{ (box.x1/img_width)*100 }}%; top: {{ (box.y1/img_height)*100 }}%; width: {{ ((box.x2-box.x1)/img_width)*100 }}%; height: {{ ((box.y2-box.y1)/img_height)*100 }}%;">
                                                            <div class="tooltip" style="display: block !important; width: 140px !important; min-width: 140px !important; background-color: rgba(0,0,0,0.95) !important; padding: 8px 12px !important; position: relative; white-space: nowrap !important; font-size: 0.55rem !important;"> 
                                                                <div style="font-weight: bold; border-bottom: 1px solid #444; margin-bottom: 8px; width: max-content; min-width: 100%;">Class Breakdown</div>
                                                                {% for label, score in box.scores.items() %}
                                                                    <div style="display: flex; justify-content: space-between; width: 100%; gap: 10px;">
                                                                        <span class="label">{{ label.replace("adultmale", "adult male").replace("adultfemale", "adult female").replace('_',' ').title() }}:</span>
                                                                        <span class="score">{{ (score*100) | round(1) }}%</span>
                                                                    </div>
                                                                {% endfor %}
                                                            </div>
                                                        </div>
                                                    {% endfor %}
                                                    {% for box in clump_metaData%}
                                                        <div class="box-overlay"
                                                            style="left: {{ (box.x1/img_width)*100 }}%; top: {{ (box.y1/img_height)*100 }}%; width: {{ ((box.x2-box.x1)/img_width)*100 }}%; height: {{ ((box.y2-box.y1)/img_height)*100 }}%; border: 2px dashed #ffcc00; position: absolute;">
                                                            
                                                            <div class="tooltip" style="position: absolute; display: none; width: 220px !important; min-width: 220px !important; background-color: rgba(0,0,0,0.95) !important; color: #fff !important; padding: 12px !important; border-radius: 6px !important; box-shadow: 0 4px 15px rgba(0,0,0,0.5); top: 105%; left: 0; z-index: 999999; font-family: sans-serif; box-sizing: border-box;">
                                                                <div style="font-weight: bold; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid #444; margin-bottom: 8px; padding-bottom: 4px; color: #ffcc00 !important; width: 100%;">Clump Data Summary</div>
                                                                <div style="display: flex; justify-content: space-between; align-items: center; width: 100%; gap: 8px; font-size: 0.7rem !important;">
                                                                    <span class="label">Expected Female Count:</span>
                                                                    <span class="score">{{ (box.expected_female_count) | round(3) }}</span>
                                                                </div>
                                                            </div>
                                                        </div>
                                                    {% endfor %}
                                                </div>
                                            </div> 
                                        </div>  
                                    </div>
                                {% endfor %}                  
                            </div>
                            <!-- Controls -->
                            <button class="carousel-control-prev" type="button" data-bs-target="#processedCarousel" data-bs-slide="prev">
                                <span class="carousel-control-prev-icon" aria-hidden="true"></span>
                                <span class="visually-hidden">Previous</span>
                            </button>
                            <button class="carousel-control-next" type="button" data-bs-target="#processedCarousel" data-bs-slide="next">
                                <span class="carousel-control-next-icon" aria-hidden="true"></span>
                                <span class="visually-hidden">Next</span>
                            </button>
                        </div>
                        <!-- <div class="filename-box"> Filename: {{ image_data[0].filename }}</div> --> 
                    {% endif %}
                    <div class="inner-glass-bottom">
                        <div class="d-flex align-items-center gap-3">
                            <div class="form-check form-switch mb-0">
                                <input class="form-check-input" type="checkbox" id="showBoxesCheckbox" onchange="toggleBoxes()">
                                <label class="form-check-label text-white" for="showBoxesCheckbox">Show Bounding Boxes</label>
                            </div>
                            <button class="glass-btn" id="zoomInBtn" type="button" onclick="zoomIn()" title="Zoom In">+</button>
                            <button class="glass-btn" id="zoomOutBtn" type="button" onclick="zoomOut()" title="Zoom Out">&minus;</button>
                            <button class="glass-btn" id="resetBtn" type="button" onclick="resetView()" title="Reset View">&#8634;</button>
                        </div>
                    </div>
                </div>
                <div class="glass-panel history-panel p-4">
                    <h3>Upload History</h3>
                    <div style="margin-top: 30px; text-align: center;">
                        <a href="/download" class="glass-btn">Download Upload History as CSV</a>
                    </div>
                    <div class="table-responsive">
                        {% if stats_table and stats_table|length > 0 %}
                        <table>
                            <thead>
                                <tr>
                                    <th>Time</th>
                                    <th class="filename-col">Filename</th>
                                    <th># Seals</th>
                                    <th>Adult Male</th>
                                    <th>Adult Female</th>
                                    <th>Pup</th>
                                    <th>Weaner</th>
                                    <th>Juvenile</th>
                                
                                    
                                </tr>
                            </thead>
                            <tbody>
                            {% for row in stats_table %}
                                <tr>
                                    <td>{{ row.timestamp }}</td>
                                    <td class="filename-col">{{ row.filename }}</td>
                                    <td>{{ row.seals }}</td>
                                    <td>{{ row.adultmale }}</td>
                                    <td>{{ row.adultfemale }}</td>
                                    <td>{{ row.pup }}</td>
                                    <td>{{ row.weaner }}</td>
                                    <td>{{ row.juvenile }}</td>
                                    
                                    
                                    
                                </tr>
                            {% endfor %}
                            </tbody>
                        </table>
                        {% else %}
                            <p style="text-align:center; color:#ddd; margin-top:20px;">No uploads yet.</p>
                        {% endif %}
                    </div>
                </div>
            </div>
        </div>
    </body>
</html>
"""

def format_to_range_string(float_value):
    """Converts Decimal Seal Expected Count into a clean range string or an expected whole number"""
    base_int = int(float_value)

    if float_value == base_int:
        return str(base_int)
    lower_bound = base_int - 1
    upper_bound = base_int

    return f"{lower_bound}-{upper_bound}"



@app.route("/", methods=["GET"])
def index():

    return render_template_string(
        HTML_TEMPLATE,
        beach_params=BEACH_PARAMS,
        stats_table=stats_table,
        image_data=processed_images
    )


@app.route("/process", methods=["POST"])
def process():
    # Initialize Roboflow
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise Exception("ROBOFLOW_API_KEY environment variable is not set.")
    
    # read which beach user picked (default to first key)
    detection_beach = request.form.get("beach",
                next(iter(BEACH_PARAMS.keys())))

    classifier_beach = request.form.get("classifier_beach",
                                       next(iter(BEACH_PARAMS.keys())))

    #program looks up parameters for the beach that user selected (includes model version)
    params = BEACH_PARAMS.get(detection_beach)
    
    rf = Roboflow(api_key=api_key)
    project = rf.workspace().project("elephant-seals-project-mark-1")


    print("BEACH:", detection_beach)
    print("PARAMS:", params)
    print("PROJECT SLUG:", "elephant-seals-project-mark-1")  # or whatever you use
    print("MODEL VERSION REQUESTED:", params.get("model"))

    #equivalent to project.version("14 or 16").model which loads version 14 or 16 of the model depending on the beach
    model = project.version(params["model"]).model #last year


    print("USING VERSION:", params.get("model"))

    if "image" not in request.files:
        return "No file part", 400
    
    files = request.files.getlist("image")
    if not files or files[0].filename == "":
        return "No selected file(s)", 400

    image_data_list = []


    seal_metadata = []
    clump_metaData = []
    width = 0
    height = 0

    for file in files:
        # Write file.stream to a temp file on disk
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            file.save(tmp)
            tmp_path = tmp.name

        #process_cropped_image: returns stats (a raw dictionary)
        base_img, boxed_img, stats, seal_metadata, clump_metaData, width, height = process_cropped_image(tmp_path, model,
            seal_conf_lvl=params["seal_conf_lvl"],
            clump_conf_lvl=params["clump_conf_lvl"],
            overlap=params["overlap"],
            two_prong_thresh=params["two-prong_threshold"]
        )


        stats["filename"] = file.filename

        formatted_stats = {}
        for key, value in stats.items():
            if isinstance(value, str):
                formatted_stats[key] = value
            else:
                formatted_stats[key] = format_to_range_string(value)

        # Remove the temp file right away
        os.remove(tmp_path)

        #insert stats into table onto website
        stats_table.insert(0, formatted_stats)



        # without boxes
        buf = io.BytesIO()
        base_img = base_img.convert("RGB")
        base_img.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
        base_img.save(buf, format="JPEG", quality=75)
        b64_no = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.seek(0)
        buf.truncate(0)

        # with boxes
        boxed_img = boxed_img.convert("RGB")
        boxed_img.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
        boxed_img.save(buf, format="JPEG", quality=75)
        b64_yes = base64.b64encode(buf.getvalue()).decode("utf-8")
        image_data_list.append({"no": b64_no, "yes": b64_yes})

    global processed_images
    processed_images = image_data_list

    return render_template_string(
        HTML_TEMPLATE,
        beach_params=BEACH_PARAMS,
        image_data=processed_images,
        stats_table=stats_table,
        current_beach=detection_beach,
        current_classifier_beach=classifier_beach,
        seal_metadata = seal_metadata,
        clump_metaData=clump_metaData,
        img_width = width,
        img_height = height
    )


@app.route("/download", methods=["GET"])
def download():
    # Create a CSV from stats_table
    si = io.StringIO()
    fieldnames = ["timestamp", "filename", "seals", "male", "female", "pup"]
    writer = csv.DictWriter(si, fieldnames=fieldnames)
    writer.writeheader()
    for row in stats_table:
        writer.writerow(row)
    output = si.getvalue()
    si.close()

    # Return CSV as a downloadable file
    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=upload_history.csv"}
    )


if __name__ == "__main__":
    app.run(debug=True)









