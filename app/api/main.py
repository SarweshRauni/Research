from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse, HTMLResponse
import asyncio
import logging
from typing import List, Optional
from datetime import datetime, date
import json
import pandas as pd
import io

from app.models.emr_models import (
    PatientEMR, PatientDemographics, Condition, Medication, LabResult,
    VitalSigns, ClinicalNote, Allergy, Procedure, MedicalSummary,
    MedicalSummaryRequest
)
from app.services.medical_summary_engine import MedicalSummaryEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="EMR Medical Summary API",
    description="Advanced EMR processing and medical summary generation system",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Initialize the medical summary engine
summary_engine = MedicalSummaryEngine()

# In-memory storage for demo purposes (replace with database in production)
patients_db = {}
summaries_db = {}

# Authentication dependency (simplified for demo)
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    # In production, implement proper JWT token validation
    if credentials.credentials != "demo_token":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"user_id": "demo_user", "role": "healthcare_provider"}

@app.get("/", response_class=HTMLResponse)
async def root():
    """Welcome page with API documentation links."""
    return """
    <html>
        <head>
            <title>EMR Medical Summary API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
                .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
                h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
                .feature { background: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }
                a { color: #3498db; text-decoration: none; }
                a:hover { text-decoration: underline; }
                .endpoint { background: #e8f5e8; padding: 10px; margin: 5px 0; border-left: 4px solid #27ae60; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🏥 EMR Medical Summary API</h1>
                <p>Advanced Electronic Medical Record processing and intelligent medical summary generation system.</p>
                
                <h2>🚀 Key Features</h2>
                <div class="feature">
                    <strong>Comprehensive EMR Management:</strong> Store and manage complete patient records including demographics, conditions, medications, lab results, vital signs, and clinical notes.
                </div>
                <div class="feature">
                    <strong>AI-Powered Medical Summaries:</strong> Generate intelligent, clinically relevant patient summaries using advanced NLP and clinical decision support algorithms.
                </div>
                <div class="feature">
                    <strong>Clinical Decision Support:</strong> Identify risk factors, drug interactions, critical values, and generate evidence-based recommendations.
                </div>
                <div class="feature">
                    <strong>HIPAA-Ready Security:</strong> Built with healthcare data security and privacy in mind.
                </div>
                
                <h2>📚 API Documentation</h2>
                <p><a href="/docs">Interactive API Documentation (Swagger)</a></p>
                <p><a href="/redoc">Alternative Documentation (ReDoc)</a></p>
                
                <h2>🔗 Key Endpoints</h2>
                <div class="endpoint"><strong>POST /patients/</strong> - Create new patient record</div>
                <div class="endpoint"><strong>GET /patients/{patient_id}</strong> - Retrieve patient EMR data</div>
                <div class="endpoint"><strong>POST /patients/{patient_id}/summary</strong> - Generate medical summary</div>
                <div class="endpoint"><strong>POST /upload/emr-data</strong> - Bulk upload EMR data from CSV/Excel</div>
                <div class="endpoint"><strong>GET /summary/{summary_id}</strong> - Retrieve generated summary</div>
                
                <h2>🔐 Authentication</h2>
                <p>Use Bearer token authentication. For demo purposes, use token: <code>demo_token</code></p>
                
                <h2>📊 Sample Data</h2>
                <p>The API includes sample patient data for testing. Use the interactive documentation to explore all features.</p>
            </div>
        </body>
    </html>
    """

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
        "summary_engine_status": "operational"
    }

# Patient Management Endpoints

@app.post("/patients/", response_model=PatientEMR)
async def create_patient(
    patient_data: PatientEMR,
    current_user = Depends(get_current_user)
):
    """Create a new patient record."""
    try:
        patient_id = patient_data.demographics.patient_id
        if patient_id in patients_db:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Patient with ID {patient_id} already exists"
            )
        
        patients_db[patient_id] = patient_data
        logger.info(f"Created patient record for {patient_id}")
        return patient_data
    except Exception as e:
        logger.error(f"Error creating patient: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error creating patient record"
        )

@app.get("/patients/{patient_id}", response_model=PatientEMR)
async def get_patient(
    patient_id: str,
    current_user = Depends(get_current_user)
):
    """Retrieve a patient's complete EMR data."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    return patients_db[patient_id]

@app.put("/patients/{patient_id}", response_model=PatientEMR)
async def update_patient(
    patient_id: str,
    patient_data: PatientEMR,
    current_user = Depends(get_current_user)
):
    """Update a patient's EMR data."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    patient_data.demographics.patient_id = patient_id
    patient_data.last_updated = datetime.now()
    patients_db[patient_id] = patient_data
    logger.info(f"Updated patient record for {patient_id}")
    return patient_data

@app.delete("/patients/{patient_id}")
async def delete_patient(
    patient_id: str,
    current_user = Depends(get_current_user)
):
    """Delete a patient record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    del patients_db[patient_id]
    # Also clean up associated summaries
    summaries_to_delete = [sid for sid, summary in summaries_db.items() 
                          if summary.patient_id == patient_id]
    for sid in summaries_to_delete:
        del summaries_db[sid]
    
    logger.info(f"Deleted patient record for {patient_id}")
    return {"message": f"Patient {patient_id} deleted successfully"}

@app.get("/patients/")
async def list_patients(
    skip: int = 0,
    limit: int = 100,
    current_user = Depends(get_current_user)
):
    """List all patients with pagination."""
    patient_list = list(patients_db.values())[skip:skip + limit]
    return {
        "patients": [
            {
                "patient_id": p.demographics.patient_id,
                "name": f"{p.demographics.first_name} {p.demographics.last_name}",
                "age": p.demographics.age,
                "gender": p.demographics.gender,
                "last_updated": p.last_updated
            }
            for p in patient_list
        ],
        "total": len(patients_db),
        "skip": skip,
        "limit": limit
    }

# Medical Summary Endpoints

@app.post("/patients/{patient_id}/summary", response_model=MedicalSummary)
async def generate_medical_summary(
    patient_id: str,
    request: MedicalSummaryRequest,
    current_user = Depends(get_current_user)
):
    """Generate a comprehensive medical summary for a patient."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    try:
        patient_data = patients_db[patient_id]
        request.patient_id = patient_id
        
        # Generate the medical summary
        summary = await summary_engine.generate_summary(patient_data, request)
        
        # Store the summary
        summaries_db[summary.summary_id] = summary
        
        logger.info(f"Generated medical summary {summary.summary_id} for patient {patient_id}")
        return summary
    except Exception as e:
        logger.error(f"Error generating summary for patient {patient_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating medical summary"
        )

@app.get("/summary/{summary_id}", response_model=MedicalSummary)
async def get_summary(
    summary_id: str,
    current_user = Depends(get_current_user)
):
    """Retrieve a generated medical summary."""
    if summary_id not in summaries_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Summary {summary_id} not found"
        )
    
    return summaries_db[summary_id]

@app.get("/patients/{patient_id}/summaries")
async def list_patient_summaries(
    patient_id: str,
    current_user = Depends(get_current_user)
):
    """List all summaries for a patient."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    patient_summaries = [
        {
            "summary_id": summary.summary_id,
            "summary_type": summary.summary_type,
            "generated_at": summary.generated_at,
            "confidence_score": summary.summary_confidence_score,
            "completeness_score": summary.data_completeness_score
        }
        for summary in summaries_db.values()
        if summary.patient_id == patient_id
    ]
    
    return {"summaries": patient_summaries}

# Data Component Endpoints

@app.post("/patients/{patient_id}/conditions")
async def add_condition(
    patient_id: str,
    condition: Condition,
    current_user = Depends(get_current_user)
):
    """Add a condition to a patient's record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    condition.patient_id = patient_id
    patients_db[patient_id].conditions.append(condition)
    patients_db[patient_id].last_updated = datetime.now()
    return {"message": "Condition added successfully", "condition_id": condition.condition_id}

@app.post("/patients/{patient_id}/medications")
async def add_medication(
    patient_id: str,
    medication: Medication,
    current_user = Depends(get_current_user)
):
    """Add a medication to a patient's record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    medication.patient_id = patient_id
    patients_db[patient_id].medications.append(medication)
    patients_db[patient_id].last_updated = datetime.now()
    return {"message": "Medication added successfully", "medication_id": medication.medication_id}

@app.post("/patients/{patient_id}/lab-results")
async def add_lab_result(
    patient_id: str,
    lab_result: LabResult,
    current_user = Depends(get_current_user)
):
    """Add a lab result to a patient's record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    lab_result.patient_id = patient_id
    patients_db[patient_id].lab_results.append(lab_result)
    patients_db[patient_id].last_updated = datetime.now()
    return {"message": "Lab result added successfully", "lab_result_id": lab_result.lab_result_id}

@app.post("/patients/{patient_id}/vital-signs")
async def add_vital_signs(
    patient_id: str,
    vital_signs: VitalSigns,
    current_user = Depends(get_current_user)
):
    """Add vital signs to a patient's record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    vital_signs.patient_id = patient_id
    patients_db[patient_id].vital_signs.append(vital_signs)
    patients_db[patient_id].last_updated = datetime.now()
    return {"message": "Vital signs added successfully", "vital_signs_id": vital_signs.vital_signs_id}

@app.post("/patients/{patient_id}/clinical-notes")
async def add_clinical_note(
    patient_id: str,
    clinical_note: ClinicalNote,
    current_user = Depends(get_current_user)
):
    """Add a clinical note to a patient's record."""
    if patient_id not in patients_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient {patient_id} not found"
        )
    
    clinical_note.patient_id = patient_id
    patients_db[patient_id].clinical_notes.append(clinical_note)
    patients_db[patient_id].last_updated = datetime.now()
    return {"message": "Clinical note added successfully", "note_id": clinical_note.note_id}

# Bulk Data Upload Endpoints

@app.post("/upload/emr-data")
async def upload_emr_data(
    file: UploadFile = File(...),
    current_user = Depends(get_current_user)
):
    """Upload EMR data from CSV or Excel file."""
    try:
        # Read file content
        content = await file.read()
        
        # Determine file type and read accordingly
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported file format. Please use CSV or Excel files."
            )
        
        # Process the data (simplified example)
        processed_count = 0
        errors = []
        
        for index, row in df.iterrows():
            try:
                # This is a simplified example - you'd need more sophisticated parsing
                # based on your specific data format
                if 'patient_id' in row and pd.notna(row['patient_id']):
                    patient_id = str(row['patient_id'])
                    
                    # Create or update patient record
                    if patient_id not in patients_db:
                        # Create new patient with minimal demographics
                        demo = PatientDemographics(
                            patient_id=patient_id,
                            first_name=row.get('first_name', 'Unknown'),
                            last_name=row.get('last_name', 'Unknown'),
                            date_of_birth=pd.to_datetime(row.get('date_of_birth', '1900-01-01')).date(),
                            gender=row.get('gender', 'Unknown')
                        )
                        patients_db[patient_id] = PatientEMR(demographics=demo)
                    
                    processed_count += 1
            except Exception as e:
                errors.append(f"Row {index + 1}: {str(e)}")
        
        return {
            "message": f"Processed {processed_count} records",
            "total_rows": len(df),
            "processed": processed_count,
            "errors": errors[:10]  # Limit to first 10 errors
        }
    
    except Exception as e:
        logger.error(f"Error uploading EMR data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error processing uploaded file"
        )

# Analytics Endpoints

@app.get("/analytics/dashboard")
async def get_analytics_dashboard(
    current_user = Depends(get_current_user)
):
    """Get analytics dashboard data."""
    total_patients = len(patients_db)
    total_summaries = len(summaries_db)
    
    # Calculate some basic statistics
    avg_age = sum(p.demographics.age for p in patients_db.values()) / total_patients if total_patients > 0 else 0
    
    # Count conditions
    condition_counts = {}
    for patient in patients_db.values():
        for condition in patient.conditions:
            condition_counts[condition.condition_name] = condition_counts.get(condition.condition_name, 0) + 1
    
    # Count medications
    medication_counts = {}
    for patient in patients_db.values():
        for medication in patient.medications:
            medication_counts[medication.medication_name] = medication_counts.get(medication.medication_name, 0) + 1
    
    # Get top conditions and medications
    top_conditions = sorted(condition_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    top_medications = sorted(medication_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    
    return {
        "summary_statistics": {
            "total_patients": total_patients,
            "total_summaries": total_summaries,
            "average_age": round(avg_age, 1)
        },
        "top_conditions": [{"name": name, "count": count} for name, count in top_conditions],
        "top_medications": [{"name": name, "count": count} for name, count in top_medications],
        "recent_activity": {
            "recent_patients": len([p for p in patients_db.values() 
                                   if p.last_updated >= datetime.now().replace(hour=0, minute=0, second=0)]),
            "recent_summaries": len([s for s in summaries_db.values() 
                                    if s.generated_at >= datetime.now().replace(hour=0, minute=0, second=0)])
        }
    }

# Search and Filter Endpoints

@app.get("/search/patients")
async def search_patients(
    query: str = "",
    age_min: Optional[int] = None,
    age_max: Optional[int] = None,
    gender: Optional[str] = None,
    condition: Optional[str] = None,
    current_user = Depends(get_current_user)
):
    """Search patients with various filters."""
    results = []
    
    for patient in patients_db.values():
        # Text search in name
        if query and query.lower() not in f"{patient.demographics.first_name} {patient.demographics.last_name}".lower():
            continue
        
        # Age filter
        if age_min and patient.demographics.age < age_min:
            continue
        if age_max and patient.demographics.age > age_max:
            continue
        
        # Gender filter
        if gender and patient.demographics.gender.value.lower() != gender.lower():
            continue
        
        # Condition filter
        if condition:
            patient_conditions = [c.condition_name.lower() for c in patient.conditions]
            if not any(condition.lower() in pc for pc in patient_conditions):
                continue
        
        results.append({
            "patient_id": patient.demographics.patient_id,
            "name": f"{patient.demographics.first_name} {patient.demographics.last_name}",
            "age": patient.demographics.age,
            "gender": patient.demographics.gender,
            "conditions_count": len(patient.conditions),
            "medications_count": len(patient.medications)
        })
    
    return {"results": results, "count": len(results)}

# Initialize with sample data
@app.on_event("startup")
async def initialize_sample_data():
    """Initialize the system with sample patient data for demonstration."""
    try:
        # Create sample patient
        from datetime import date
        
        demo = PatientDemographics(
            patient_id="demo_patient_001",
            first_name="John",
            last_name="Doe",
            date_of_birth=date(1960, 5, 15),
            gender="Male",
            phone="555-1234",
            email="john.doe@example.com"
        )
        
        # Sample conditions
        conditions = [
            Condition(
                patient_id="demo_patient_001",
                condition_name="Type 2 Diabetes Mellitus",
                icd_10_code="E11.9",
                severity="Moderate",
                status="Chronic",
                onset_date=date(2018, 3, 10)
            ),
            Condition(
                patient_id="demo_patient_001",
                condition_name="Hypertension",
                icd_10_code="I10",
                severity="Mild",
                status="Active",
                onset_date=date(2015, 8, 22)
            )
        ]
        
        # Sample medications
        medications = [
            Medication(
                patient_id="demo_patient_001",
                medication_name="Metformin",
                dosage="500mg",
                frequency="Twice daily",
                prescribing_physician="Dr. Smith",
                start_date=date(2018, 3, 15),
                status="Active",
                indication="Type 2 Diabetes"
            ),
            Medication(
                patient_id="demo_patient_001",
                medication_name="Lisinopril",
                dosage="10mg",
                frequency="Once daily",
                prescribing_physician="Dr. Smith",
                start_date=date(2015, 8, 25),
                status="Active",
                indication="Hypertension"
            )
        ]
        
        # Create sample patient EMR
        sample_patient = PatientEMR(
            demographics=demo,
            conditions=conditions,
            medications=medications
        )
        
        # Store sample patient
        patients_db["demo_patient_001"] = sample_patient
        
        logger.info("Sample data initialized successfully")
    except Exception as e:
        logger.error(f"Error initializing sample data: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)