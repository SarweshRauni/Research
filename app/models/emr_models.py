from datetime import datetime, date
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
from enum import Enum
import uuid

class GenderEnum(str, Enum):
    MALE = "Male"
    FEMALE = "Female"
    OTHER = "Other"
    UNKNOWN = "Unknown"

class BloodTypeEnum(str, Enum):
    A_POSITIVE = "A+"
    A_NEGATIVE = "A-"
    B_POSITIVE = "B+"
    B_NEGATIVE = "B-"
    AB_POSITIVE = "AB+"
    AB_NEGATIVE = "AB-"
    O_POSITIVE = "O+"
    O_NEGATIVE = "O-"
    UNKNOWN = "Unknown"

class SeverityEnum(str, Enum):
    MILD = "Mild"
    MODERATE = "Moderate"
    SEVERE = "Severe"
    CRITICAL = "Critical"

class StatusEnum(str, Enum):
    ACTIVE = "Active"
    INACTIVE = "Inactive"
    RESOLVED = "Resolved"
    CHRONIC = "Chronic"

class PatientDemographics(BaseModel):
    patient_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    first_name: str
    last_name: str
    date_of_birth: date
    gender: GenderEnum
    blood_type: Optional[BloodTypeEnum] = BloodTypeEnum.UNKNOWN
    phone: Optional[str] = None
    email: Optional[str] = None
    address: Optional[str] = None
    emergency_contact: Optional[str] = None
    insurance_info: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    @property
    def age(self) -> int:
        today = date.today()
        return today.year - self.date_of_birth.year - (
            (today.month, today.day) < (self.date_of_birth.month, self.date_of_birth.day)
        )

class Condition(BaseModel):
    condition_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    condition_name: str
    icd_10_code: Optional[str] = None
    severity: SeverityEnum = SeverityEnum.MILD
    status: StatusEnum = StatusEnum.ACTIVE
    onset_date: Optional[date] = None
    resolution_date: Optional[date] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class Medication(BaseModel):
    medication_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    medication_name: str
    generic_name: Optional[str] = None
    dosage: str
    frequency: str
    route: str = "Oral"
    prescribing_physician: str
    start_date: date
    end_date: Optional[date] = None
    status: StatusEnum = StatusEnum.ACTIVE
    indication: Optional[str] = None
    side_effects: Optional[List[str]] = []
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class LabResult(BaseModel):
    lab_result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    test_name: str
    test_code: Optional[str] = None
    result_value: str
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    status: str = "Final"
    abnormal_flag: Optional[str] = None
    test_date: datetime
    ordering_physician: str
    lab_name: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class VitalSigns(BaseModel):
    vital_signs_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    measurement_date: datetime
    systolic_bp: Optional[int] = None
    diastolic_bp: Optional[int] = None
    heart_rate: Optional[int] = None
    temperature: Optional[float] = None
    respiratory_rate: Optional[int] = None
    oxygen_saturation: Optional[float] = None
    weight: Optional[float] = None
    height: Optional[float] = None
    bmi: Optional[float] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    
    @validator('bmi', pre=True, always=True)
    def calculate_bmi(cls, v, values):
        if v is not None:
            return v
        weight = values.get('weight')
        height = values.get('height')
        if weight and height and height > 0:
            return round(weight / ((height / 100) ** 2), 2)
        return None

class ClinicalNote(BaseModel):
    note_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    note_type: str  # Progress Note, Discharge Summary, Consultation, etc.
    note_date: datetime
    author: str
    department: Optional[str] = None
    chief_complaint: Optional[str] = None
    history_present_illness: Optional[str] = None
    physical_examination: Optional[str] = None
    assessment: Optional[str] = None
    plan: Optional[str] = None
    full_note_text: str
    created_at: datetime = Field(default_factory=datetime.now)

class Allergy(BaseModel):
    allergy_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    allergen: str
    allergy_type: str  # Drug, Food, Environmental, etc.
    severity: SeverityEnum = SeverityEnum.MILD
    reaction: Optional[str] = None
    onset_date: Optional[date] = None
    status: StatusEnum = StatusEnum.ACTIVE
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class Procedure(BaseModel):
    procedure_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    procedure_name: str
    cpt_code: Optional[str] = None
    procedure_date: datetime
    performing_physician: str
    department: Optional[str] = None
    indication: Optional[str] = None
    outcome: Optional[str] = None
    complications: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class PatientEMR(BaseModel):
    """Complete EMR record for a patient"""
    demographics: PatientDemographics
    conditions: List[Condition] = []
    medications: List[Medication] = []
    lab_results: List[LabResult] = []
    vital_signs: List[VitalSigns] = []
    clinical_notes: List[ClinicalNote] = []
    allergies: List[Allergy] = []
    procedures: List[Procedure] = []
    last_updated: datetime = Field(default_factory=datetime.now)

class MedicalSummaryRequest(BaseModel):
    patient_id: str
    summary_type: str = "comprehensive"  # comprehensive, brief, focused
    focus_areas: Optional[List[str]] = []  # medications, conditions, labs, etc.
    date_range_start: Optional[date] = None
    date_range_end: Optional[date] = None
    include_recommendations: bool = True

class MedicalSummary(BaseModel):
    summary_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    summary_type: str
    generated_at: datetime = Field(default_factory=datetime.now)
    patient_overview: str
    active_conditions: str
    current_medications: str
    recent_lab_results: str
    vital_signs_summary: str
    clinical_highlights: str
    risk_factors: List[str] = []
    recommendations: List[str] = []
    red_flags: List[str] = []
    care_coordination_notes: str
    summary_confidence_score: float = Field(ge=0.0, le=1.0)
    data_completeness_score: float = Field(ge=0.0, le=1.0)