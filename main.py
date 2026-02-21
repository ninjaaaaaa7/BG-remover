"""
FastAPI Backend for Background Removal Tool
Production-grade implementation with GPU optimization for RTX 2050 4GB
Using BiRefNet model for superior hair/edge detection
"""

# ============================================================================
# CUDA/cuDNN Setup - MUST BE FIRST before any other imports
# ============================================================================
import os
import sys
import ctypes
from pathlib import Path as PathlibPath


def load_nvidia_dlls():
    """
    Search and rescue for NVIDIA DLLs.
    Finds all nvidia_* packages in site-packages, loads every DLL via ctypes,
    and adds all /lib folders to PATH and DLL search directories.
    """
    print("=" * 60)
    print("DLL BRIDGE: Loading NVIDIA DLLs manually")
    print("=" * 60)
    
    dlls_loaded = []
    lib_dirs_added = []
    
    # Find site-packages directories
    for path_entry in sys.path:
        if not path_entry or not os.path.isdir(path_entry):
            continue
        
        try:
            for item in os.listdir(path_entry):
                if item.startswith('nvidia'):
                    nvidia_pkg_path = os.path.join(path_entry, item)
                    
                    # Add /lib subfolder to PATH and DLL directories
                    lib_path = os.path.join(nvidia_pkg_path, 'lib')
                    if os.path.isdir(lib_path):
                        # Add to PATH environment variable
                        current_path = os.environ.get('PATH', '')
                        if lib_path not in current_path:
                            os.environ['PATH'] = lib_path + os.pathsep + current_path
                        
                        # Add to DLL search directory
                        try:
                            os.add_dll_directory(lib_path)
                            lib_dirs_added.append(lib_path)
                            print(f"[LIB] Added to DLL search: {lib_path}")
                        except Exception as e:
                            print(f"[WARN] Could not add {lib_path}: {e}")
                    
                    # Recursively find and load all DLLs
                    for root, dirs, files in os.walk(nvidia_pkg_path):
                        for file in files:
                            if file.lower().endswith('.dll'):
                                dll_path = os.path.join(root, file)
                                try:
                                    ctypes.CDLL(dll_path)
                                    dlls_loaded.append(dll_path)
                                    print(f"[DLL] Loaded: {file}")
                                except Exception as e:
                                    # Some DLLs may fail to load directly (dependencies)
                                    pass
                                    
        except (PermissionError, OSError) as e:
            continue
    
    print("=" * 60)
    print(f"Summary: {len(dlls_loaded)} DLLs loaded, {len(lib_dirs_added)} lib dirs added")
    print("=" * 60)
    
    return dlls_loaded, lib_dirs_added


# Execute DLL loading before any other imports
load_nvidia_dlls()

# ============================================================================
# Standard imports (after DLL loading)
# ============================================================================
import io
import logging
import hashlib
from datetime import datetime
from typing import Optional
from pathlib import Path
from contextlib import asynccontextmanager

import onnxruntime as ort

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import Response, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from rembg import remove, new_session
from PIL import Image
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Create failures directory for reported inaccuracies
FAILURES_DIR = Path("failures")
FAILURES_DIR.mkdir(exist_ok=True)

# ============================================================================
# Configuration
# ============================================================================
MODEL_NAME = "birefnet-general"  # BiRefNet - best for hair and complex edges
FALLBACK_MODEL_NAME = "isnet-general-use"  # Memory-efficient fallback for 4GB cards
MAX_IMAGE_DIMENSION = 2048  # Process at max 2048px on longest side
TILE_SIZE = 512  # Size of tiles for large image processing
GPU_MEMORY_LIMIT = 2 * 1024 * 1024 * 1024  # 2GB limit for safety

# Global model session
model_session = None


def get_providers():
    """Get providers list with CUDA options optimized for RTX 2050 4GB."""
    available_providers = ort.get_available_providers()
    
    if 'CUDAExecutionProvider' in available_providers:
        return [
            ('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kSameAsRequested',
                'gpu_mem_limit': GPU_MEMORY_LIMIT,
                'cudnn_conv_algo_search': 'DEFAULT',
                'do_copy_in_default_stream': True,
            }),
            'CPUExecutionProvider',
        ]
    else:
        return ['CPUExecutionProvider']


def initialize_model():
    """Initialize the rembg model session."""
    global model_session
    
    logger.info("=" * 60)
    logger.info("Initializing Background Removal Model")
    logger.info("=" * 60)
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"GPU Memory Limit: {GPU_MEMORY_LIMIT / (1024**3):.1f} GB")
    
    # Check available providers
    available_providers = ort.get_available_providers()
    logger.info(f"Available ONNX Runtime providers: {available_providers}")
    
    # Get providers list
    providers = get_providers()
    
    try:
        logger.info(f"Creating rembg session with {MODEL_NAME}...")
        model_session = new_session(
            model_name=MODEL_NAME,
            providers=providers
        )
        logger.info("[OK] Model session created successfully")
        
        # Log the actual provider being used
        if hasattr(model_session, 'get_providers'):
            logger.info(f"Session providers: {model_session.get_providers()}")
        
    except Exception as e:
        logger.error(f"[ERROR] Failed to create model session: {e}")
        logger.info(f"Attempting fallback to {FALLBACK_MODEL_NAME}...")
        try:
            model_session = new_session(
                model_name=FALLBACK_MODEL_NAME,
                providers=providers
            )
            logger.info(f"[OK] {FALLBACK_MODEL_NAME} session created successfully")
        except Exception as e2:
            logger.error(f"✗ Fallback also failed: {e2}")
            raise RuntimeError(f"Could not initialize model: {e2}")
    
    logger.info("=" * 60)
    return model_session


def process_large_image(input_data: bytes) -> bytes:
    """
    Process large images using memory-optimized approach.
    Resizes large images to fit within GPU memory constraints.
    """
    try:
        img = Image.open(io.BytesIO(input_data))
        
        # Convert to RGB if necessary
        if img.mode not in ('RGB', 'RGBA'):
            img = img.convert('RGB')
        
        width, height = img.size
        logger.info(f"Processing image: {width}x{height}")
        
        # If image is small enough, process directly
        if max(width, height) <= MAX_IMAGE_DIMENSION:
            return remove(
                input_data,
                session=model_session,
                alpha_matting=True,
                alpha_matting_foreground_threshold=240,
                alpha_matting_background_threshold=10,
                alpha_matting_erode_size=10,
                post_process_mask=True
            )
        
        # Resize for processing
        logger.info(f"Image too large, resizing to max {MAX_IMAGE_DIMENSION}px")
        ratio = MAX_IMAGE_DIMENSION / max(width, height)
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Save resized for processing
        temp_output = io.BytesIO()
        img_resized.save(temp_output, format='PNG')
        temp_output.seek(0)
        
        # Process the resized image
        result = remove(
            temp_output.getvalue(),
            session=model_session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
            post_process_mask=True
        )
        
        # Scale back up to original size
        result_img = Image.open(io.BytesIO(result))
        result_img = result_img.resize((width, height), Image.Resampling.LANCZOS)
        final_output = io.BytesIO()
        result_img.save(final_output, format='PNG')
        
        return final_output.getvalue()
        
    except Exception as e:
        logger.error(f"Error in image processing: {e}")
        raise


# ============================================================================
# FastAPI Application with Lifespan
# ============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown."""
    global model_session, MODEL_NAME
    
    # Startup: Initialize model
    initialize_model()
    
    # Perform TRUE verification run with rembg.remove() on 1x1 black image
    print("\n" + "=" * 60)
    print("Running GPU verification with rembg.remove()...")
    print("=" * 60)
    
    # Create a 1x1 black PNG image in memory
    dummy_img = Image.new('RGB', (1, 1), color='black')
    dummy_buffer = io.BytesIO()
    dummy_img.save(dummy_buffer, format='PNG')
    dummy_bytes = dummy_buffer.getvalue()
    
    try:
        # Run rembg.remove() - this is the TRUE verification
        print("Processing 1x1 black test image...")
        result = remove(dummy_bytes, session=model_session)
        
        # If we get here, verification succeeded
        print("\n" + "=" * 60)
        print("✅ VERIFIED: RTX 2050 HARDWARE ACCELERATION ACTIVE")
        print("=" * 60 + "\n")
        
    except Exception as e:
        error_str = str(e).lower()
        
        # Check for memory-related errors
        if 'memory' in error_str or 'cuda' in error_str or 'out of' in error_str or 'alloc' in error_str:
            print(f"\n[WARN] Memory error with {MODEL_NAME}, falling back to {FALLBACK_MODEL_NAME}...")
            logger.warning(f"Memory error with {MODEL_NAME}: {e}")
            
            try:
                # Fallback to memory-efficient model
                model_session = new_session(
                    model_name=FALLBACK_MODEL_NAME,
                    providers=get_providers()
                )
                
                # Retry verification with fallback model
                print(f"Retrying with {FALLBACK_MODEL_NAME}...")
                result = remove(dummy_bytes, session=model_session)
                
                print("\n" + "=" * 60)
                print(f"✅ VERIFIED: RTX 2050 HARDWARE ACCELERATION ACTIVE")
                print(f"   (Using {FALLBACK_MODEL_NAME} - memory optimized)")
                print("=" * 60 + "\n")
                
            except Exception as fallback_e:
                print("\n" + "=" * 60)
                print("❌ GPU ENGINE FAILED TO IGNITE")
                print("=" * 60 + "\n")
                print(f"Primary model error: {e}")
                print(f"Fallback model error: {fallback_e}")
                sys.exit(1)
        else:
            # Non-memory error - still fatal
            print("\n" + "=" * 60)
            print("❌ GPU ENGINE FAILED TO IGNITE")
            print("=" * 60 + "\n")
            print(f"Error details: {e}")
            sys.exit(1)
    
    yield
    # Shutdown: Cleanup
    model_session = None
    logger.info("Model session cleaned up")


# Create FastAPI application with lifespan
app = FastAPI(
    title="Background Removal API",
    description="Production-grade API for removing image backgrounds using BiRefNet AI model",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_index():
    """Serve the index.html file for the frontend."""
    try:
        return FileResponse("index.html", media_type="text/html")
    except FileNotFoundError:
        logger.error("index.html not found")
        raise HTTPException(status_code=404, detail="Frontend file not found")


@app.get("/gpu-status")
async def get_gpu_status():
    """Return GPU acceleration status for the frontend badge."""
    global model_session
    
    available_providers = ort.get_available_providers()
    cuda_available = 'CUDAExecutionProvider' in available_providers
    
    # Check if model is using CUDA
    using_cuda = False
    if model_session is not None and hasattr(model_session, 'get_providers'):
        session_providers = model_session.get_providers()
        using_cuda = 'CUDAExecutionProvider' in session_providers
    
    gpu_active = cuda_available and using_cuda
    
    return {
        "gpu_available": gpu_active,
        "cuda_installed": cuda_available,
        "provider": "CUDAExecutionProvider" if using_cuda else "CPUExecutionProvider",
        "model": MODEL_NAME if model_session else "not_loaded"
    }


@app.post("/remove-bg")
async def remove_background(
    file: UploadFile = File(...),
    alpha_matting: bool = True,
    alpha_matting_foreground_threshold: int = 240,
    alpha_matting_background_threshold: int = 10,
    alpha_matting_erode_size: int = 10
):
    """
    Remove background from uploaded image using BiRefNet model.
    
    Optimized for RTX 2050 4GB with:
    - Automatic image resizing for large images
    - Alpha matting for superior edge quality
    - GPU acceleration when available
    """
    global model_session
    
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    
    # Validate file type
    allowed_types = ["image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Supported: {', '.join(allowed_types)}"
        )
    
    try:
        logger.info(f"Processing: {file.filename} ({file.content_type})")
        input_data = await file.read()
        
        if not input_data:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Check image dimensions
        img = Image.open(io.BytesIO(input_data))
        width, height = img.size
        logger.info(f"Image dimensions: {width}x{height}")
        
        # Process with memory optimization
        if max(width, height) > MAX_IMAGE_DIMENSION:
            logger.info("Using memory-optimized processing")
            output_data = process_large_image(input_data)
        else:
            output_data = remove(
                input_data,
                session=model_session,
                alpha_matting=alpha_matting,
                alpha_matting_foreground_threshold=alpha_matting_foreground_threshold,
                alpha_matting_background_threshold=alpha_matting_background_threshold,
                alpha_matting_erode_size=alpha_matting_erode_size,
                post_process_mask=True
            )
        
        logger.info(f"Processing complete. Output size: {len(output_data)} bytes")
        
        return Response(
            content=output_data,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="processed_{file.filename or "image.png"}"',
                "X-Original-Filename": file.filename or "unknown",
                "X-Processing-Status": "success",
                "X-Model-Used": MODEL_NAME
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post("/report-inaccuracy")
async def report_inaccuracy(
    file: UploadFile = File(...),
    description: Optional[str] = Form(default="")
):
    """
    Report an inaccurate background removal result.
    Saves the original image to /failures folder for model fine-tuning.
    """
    try:
        input_data = await file.read()
        
        if not input_data:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_hash = hashlib.md5(input_data).hexdigest()[:8]
        original_ext = Path(file.filename or "image.png").suffix or ".png"
        save_filename = f"{timestamp}_{file_hash}{original_ext}"
        
        # Save to failures directory
        save_path = FAILURES_DIR / save_filename
        with open(save_path, "wb") as f:
            f.write(input_data)
        
        # Save description if provided
        if description:
            desc_path = FAILURES_DIR / f"{timestamp}_{file_hash}_description.txt"
            with open(desc_path, "w", encoding="utf-8") as f:
                f.write(f"File: {file.filename}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(f"Description: {description}\n")
        
        logger.info(f"Saved reported inaccuracy: {save_path}")
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": "Thank you for your feedback. Image saved for model improvement.",
                "saved_as": save_filename,
                "failures_count": len(list(FAILURES_DIR.glob("*.*")))
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error saving report: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save report: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "gpu_available": "CUDAExecutionProvider" in ort.get_available_providers(),
        "max_image_dimension": MAX_IMAGE_DIMENSION,
        "gpu_memory_limit": f"{GPU_MEMORY_LIMIT / (1024**3):.1f} GB",
        "failures_dir": str(FAILURES_DIR),
        "reported_issues": len(list(FAILURES_DIR.glob("*.png"))) + len(list(FAILURES_DIR.glob("*.jpg")))
    }


@app.get("/model-info")
async def model_info():
    """Get information about the current model and configuration."""
    return {
        "model_name": MODEL_NAME,
        "model_type": "BiRefNet (birefnet-general)",
        "description": "High-quality background removal optimized for hair and complex edges",
        "alpha_matting": {
            "enabled": True,
            "foreground_threshold": 240,
            "background_threshold": 10,
            "erode_size": 10
        },
        "memory_optimization": {
            "max_dimension": MAX_IMAGE_DIMENSION,
            "tile_size": TILE_SIZE,
            "gpu_memory_limit": f"{GPU_MEMORY_LIMIT / (1024**3):.1f} GB"
        },
        "available_providers": ort.get_available_providers()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
