import re
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import logging

# NLP and ML imports
import spacy
from textstat import flesch_reading_ease
from transformers import pipeline, AutoTokenizer, AutoModel
import torch
from sentence_transformers import SentenceTransformer

from app.models.emr_models import (
    PatientEMR, MedicalSummary, MedicalSummaryRequest,
    StatusEnum, SeverityEnum, Condition, Medication, LabResult, VitalSigns
)

logger = logging.getLogger(__name__)

class MedicalSummaryEngine:
    """
    Advanced medical summary engine that processes EMR data and generates
    comprehensive, clinically relevant patient summaries.
    """
    
    def __init__(self):
        self.nlp = None
        self.summarization_model = None
        self.embedding_model = None
        self._initialize_models()
        
        # Clinical reference data
        self.critical_lab_values = {
            'hemoglobin': {'low': 8.0, 'high': 18.0, 'unit': 'g/dL'},
            'glucose': {'low': 70, 'high': 200, 'unit': 'mg/dL'},
            'creatinine': {'low': 0.6, 'high': 1.3, 'unit': 'mg/dL'},
            'potassium': {'low': 3.5, 'high': 5.0, 'unit': 'mEq/L'},
            'sodium': {'low': 135, 'high': 145, 'unit': 'mEq/L'},
            'troponin': {'low': 0, 'high': 0.04, 'unit': 'ng/mL'}
        }
        
        self.medication_classes = {
            'anticoagulants': ['warfarin', 'heparin', 'apixaban', 'rivaroxaban'],
            'diabetes': ['metformin', 'insulin', 'glipizide', 'glyburide'],
            'hypertension': ['lisinopril', 'amlodipine', 'metoprolol', 'hydrochlorothiazide'],
            'cardiac': ['digoxin', 'furosemide', 'carvedilol', 'atorvastatin'],
            'antibiotics': ['amoxicillin', 'azithromycin', 'ciprofloxacin', 'cephalexin']
        }
        
        self.high_risk_conditions = {
            'cardiovascular': ['myocardial infarction', 'heart failure', 'stroke', 'atrial fibrillation'],
            'metabolic': ['diabetes', 'kidney disease', 'liver disease'],
            'respiratory': ['copd', 'asthma', 'pneumonia', 'respiratory failure'],
            'oncologic': ['cancer', 'malignancy', 'tumor', 'metastasis']
        }
    
    def _initialize_models(self):
        """Initialize NLP and ML models for text processing and analysis."""
        try:
            # Load spaCy model for medical text processing
            self.nlp = spacy.load("en_core_web_sm")
            
            # Initialize sentence transformer for semantic similarity
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Initialize summarization pipeline
            self.summarization_model = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                tokenizer="facebook/bart-large-cnn"
            )
            
            logger.info("Medical summary engine models initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            # Fallback to simpler implementations if models fail to load
            self.nlp = None
            self.summarization_model = None
            self.embedding_model = None
    
    async def generate_summary(self, emr_data: PatientEMR, request: MedicalSummaryRequest) -> MedicalSummary:
        """
        Generate a comprehensive medical summary from EMR data.
        """
        try:
            # Apply date filtering if specified
            filtered_data = self._filter_by_date_range(emr_data, request)
            
            # Analyze different components
            patient_overview = self._generate_patient_overview(filtered_data)
            active_conditions = self._analyze_conditions(filtered_data)
            current_medications = self._analyze_medications(filtered_data)
            recent_labs = self._analyze_lab_results(filtered_data)
            vitals_summary = self._analyze_vital_signs(filtered_data)
            clinical_highlights = self._extract_clinical_highlights(filtered_data)
            
            # Risk assessment and recommendations
            risk_factors = self._identify_risk_factors(filtered_data)
            recommendations = self._generate_recommendations(filtered_data)
            red_flags = self._identify_red_flags(filtered_data)
            
            # Care coordination notes
            care_coordination = self._generate_care_coordination_notes(filtered_data)
            
            # Calculate confidence and completeness scores
            confidence_score = self._calculate_confidence_score(filtered_data)
            completeness_score = self._calculate_data_completeness_score(filtered_data)
            
            return MedicalSummary(
                patient_id=emr_data.demographics.patient_id,
                summary_type=request.summary_type,
                patient_overview=patient_overview,
                active_conditions=active_conditions,
                current_medications=current_medications,
                recent_lab_results=recent_labs,
                vital_signs_summary=vitals_summary,
                clinical_highlights=clinical_highlights,
                risk_factors=risk_factors,
                recommendations=recommendations,
                red_flags=red_flags,
                care_coordination_notes=care_coordination,
                summary_confidence_score=confidence_score,
                data_completeness_score=completeness_score
            )
            
        except Exception as e:
            logger.error(f"Error generating medical summary: {e}")
            raise
    
    def _filter_by_date_range(self, emr_data: PatientEMR, request: MedicalSummaryRequest) -> PatientEMR:
        """Filter EMR data by specified date range."""
        if not request.date_range_start and not request.date_range_end:
            return emr_data
        
        filtered_data = PatientEMR(demographics=emr_data.demographics)
        
        # Filter conditions
        if request.date_range_start or request.date_range_end:
            filtered_data.conditions = [
                condition for condition in emr_data.conditions
                if self._is_in_date_range(condition.onset_date, request.date_range_start, request.date_range_end)
            ]
        
        # Filter medications
        filtered_data.medications = [
            med for med in emr_data.medications
            if self._is_in_date_range(med.start_date, request.date_range_start, request.date_range_end)
        ]
        
        # Filter lab results
        filtered_data.lab_results = [
            lab for lab in emr_data.lab_results
            if self._is_in_date_range(lab.test_date.date(), request.date_range_start, request.date_range_end)
        ]
        
        # Filter vital signs
        filtered_data.vital_signs = [
            vital for vital in emr_data.vital_signs
            if self._is_in_date_range(vital.measurement_date.date(), request.date_range_start, request.date_range_end)
        ]
        
        # Filter clinical notes
        filtered_data.clinical_notes = [
            note for note in emr_data.clinical_notes
            if self._is_in_date_range(note.note_date.date(), request.date_range_start, request.date_range_end)
        ]
        
        return filtered_data
    
    def _is_in_date_range(self, item_date: Optional[date], start_date: Optional[date], end_date: Optional[date]) -> bool:
        """Check if a date falls within the specified range."""
        if not item_date:
            return True
        
        if start_date and item_date < start_date:
            return False
        
        if end_date and item_date > end_date:
            return False
        
        return True
    
    def _generate_patient_overview(self, emr_data: PatientEMR) -> str:
        """Generate a comprehensive patient overview."""
        demo = emr_data.demographics
        
        overview_parts = [
            f"{demo.first_name} {demo.last_name} is a {demo.age}-year-old {demo.gender.value.lower()}",
        ]
        
        # Add significant conditions
        active_conditions = [c for c in emr_data.conditions if c.status == StatusEnum.ACTIVE]
        if active_conditions:
            condition_names = [c.condition_name for c in active_conditions[:3]]  # Top 3
            if len(active_conditions) > 3:
                condition_names.append(f"and {len(active_conditions) - 3} other conditions")
            overview_parts.append(f"with a medical history significant for {', '.join(condition_names)}")
        
        # Add current medications count
        active_meds = [m for m in emr_data.medications if m.status == StatusEnum.ACTIVE]
        if active_meds:
            overview_parts.append(f"currently taking {len(active_meds)} medications")
        
        # Add recent clinical activity
        recent_notes = [n for n in emr_data.clinical_notes 
                       if n.note_date >= datetime.now() - timedelta(days=30)]
        if recent_notes:
            overview_parts.append(f"with {len(recent_notes)} clinical encounters in the past month")
        
        return ". ".join(overview_parts) + "."
    
    def _analyze_conditions(self, emr_data: PatientEMR) -> str:
        """Analyze and summarize patient conditions."""
        active_conditions = [c for c in emr_data.conditions if c.status == StatusEnum.ACTIVE]
        chronic_conditions = [c for c in emr_data.conditions if c.status == StatusEnum.CHRONIC]
        
        if not active_conditions and not chronic_conditions:
            return "No active medical conditions documented."
        
        summary_parts = []
        
        # Group conditions by severity
        severity_groups = defaultdict(list)
        for condition in active_conditions + chronic_conditions:
            severity_groups[condition.severity].append(condition)
        
        # Format by severity
        for severity in [SeverityEnum.CRITICAL, SeverityEnum.SEVERE, SeverityEnum.MODERATE, SeverityEnum.MILD]:
            conditions = severity_groups.get(severity, [])
            if conditions:
                condition_names = [c.condition_name for c in conditions]
                summary_parts.append(f"{severity.value} conditions: {', '.join(condition_names)}")
        
        # Identify high-risk conditions
        high_risk = self._identify_high_risk_conditions(active_conditions + chronic_conditions)
        if high_risk:
            summary_parts.append(f"High-risk conditions requiring close monitoring: {', '.join(high_risk)}")
        
        return ". ".join(summary_parts) + "." if summary_parts else "Conditions documented with routine monitoring."
    
    def _analyze_medications(self, emr_data: PatientEMR) -> str:
        """Analyze current medications and identify potential issues."""
        active_meds = [m for m in emr_data.medications if m.status == StatusEnum.ACTIVE]
        
        if not active_meds:
            return "No active medications documented."
        
        summary_parts = []
        
        # Basic medication count
        summary_parts.append(f"Currently prescribed {len(active_meds)} active medications")
        
        # Identify polypharmacy
        if len(active_meds) >= 5:
            summary_parts.append("POLYPHARMACY ALERT: Patient is taking 5 or more medications")
        
        # Group by medication class
        med_classes = defaultdict(list)
        for med in active_meds:
            med_class = self._classify_medication(med.medication_name.lower())
            if med_class:
                med_classes[med_class].append(med.medication_name)
        
        # Highlight important medication classes
        important_classes = ['anticoagulants', 'diabetes', 'cardiac']
        for med_class in important_classes:
            if med_class in med_classes:
                meds = med_classes[med_class]
                summary_parts.append(f"{med_class.title()} medications: {', '.join(meds)}")
        
        # Check for potential drug interactions
        interaction_alerts = self._check_drug_interactions(active_meds)
        if interaction_alerts:
            summary_parts.append(f"INTERACTION ALERTS: {'; '.join(interaction_alerts)}")
        
        return ". ".join(summary_parts) + "."
    
    def _analyze_lab_results(self, emr_data: PatientEMR) -> str:
        """Analyze recent lab results and identify abnormalities."""
        if not emr_data.lab_results:
            return "No recent laboratory results available."
        
        # Get most recent labs (within last 90 days)
        recent_cutoff = datetime.now() - timedelta(days=90)
        recent_labs = [lab for lab in emr_data.lab_results if lab.test_date >= recent_cutoff]
        
        if not recent_labs:
            return "No laboratory results within the past 90 days."
        
        summary_parts = []
        summary_parts.append(f"{len(recent_labs)} laboratory results from the past 90 days")
        
        # Identify critical/abnormal values
        critical_results = []
        abnormal_results = []
        
        for lab in recent_labs:
            if lab.abnormal_flag and lab.abnormal_flag.upper() in ['CRITICAL', 'PANIC']:
                critical_results.append(f"{lab.test_name}: {lab.result_value} {lab.unit or ''}")
            elif lab.abnormal_flag and lab.abnormal_flag.upper() in ['HIGH', 'LOW', 'ABNORMAL']:
                abnormal_results.append(f"{lab.test_name}: {lab.result_value} {lab.unit or ''}")
        
        if critical_results:
            summary_parts.append(f"CRITICAL VALUES: {'; '.join(critical_results)}")
        
        if abnormal_results:
            summary_parts.append(f"Abnormal values: {'; '.join(abnormal_results[:5])}")  # Limit to 5
        
        # Trend analysis for key labs
        trend_analysis = self._analyze_lab_trends(emr_data.lab_results)
        if trend_analysis:
            summary_parts.append(trend_analysis)
        
        return ". ".join(summary_parts) + "."
    
    def _analyze_vital_signs(self, emr_data: PatientEMR) -> str:
        """Analyze recent vital signs and identify trends."""
        if not emr_data.vital_signs:
            return "No vital signs documented."
        
        # Get most recent vitals (within last 30 days)
        recent_cutoff = datetime.now() - timedelta(days=30)
        recent_vitals = [v for v in emr_data.vital_signs if v.measurement_date >= recent_cutoff]
        
        if not recent_vitals:
            return "No vital signs within the past 30 days."
        
        # Get the most recent vital signs
        latest_vital = max(recent_vitals, key=lambda x: x.measurement_date)
        
        summary_parts = []
        vital_components = []
        
        # Blood pressure
        if latest_vital.systolic_bp and latest_vital.diastolic_bp:
            bp_status = self._assess_blood_pressure(latest_vital.systolic_bp, latest_vital.diastolic_bp)
            vital_components.append(f"BP {latest_vital.systolic_bp}/{latest_vital.diastolic_bp} ({bp_status})")
        
        # Heart rate
        if latest_vital.heart_rate:
            hr_status = self._assess_heart_rate(latest_vital.heart_rate)
            vital_components.append(f"HR {latest_vital.heart_rate} ({hr_status})")
        
        # Temperature
        if latest_vital.temperature:
            temp_status = self._assess_temperature(latest_vital.temperature)
            vital_components.append(f"Temp {latest_vital.temperature}°F ({temp_status})")
        
        # Oxygen saturation
        if latest_vital.oxygen_saturation:
            o2_status = self._assess_oxygen_saturation(latest_vital.oxygen_saturation)
            vital_components.append(f"O2 Sat {latest_vital.oxygen_saturation}% ({o2_status})")
        
        # BMI
        if latest_vital.bmi:
            bmi_status = self._assess_bmi(latest_vital.bmi)
            vital_components.append(f"BMI {latest_vital.bmi} ({bmi_status})")
        
        if vital_components:
            summary_parts.append(f"Most recent vitals: {'; '.join(vital_components)}")
        
        # Trend analysis
        trend_analysis = self._analyze_vital_trends(recent_vitals)
        if trend_analysis:
            summary_parts.append(trend_analysis)
        
        return ". ".join(summary_parts) + "." if summary_parts else "Vital signs within normal limits."
    
    def _extract_clinical_highlights(self, emr_data: PatientEMR) -> str:
        """Extract key clinical highlights from notes and assessments."""
        if not emr_data.clinical_notes:
            return "No clinical notes available for review."
        
        # Get recent notes (last 60 days)
        recent_cutoff = datetime.now() - timedelta(days=60)
        recent_notes = [note for note in emr_data.clinical_notes if note.note_date >= recent_cutoff]
        
        if not recent_notes:
            return "No recent clinical notes available."
        
        highlights = []
        
        # Extract key phrases from assessments and plans
        for note in recent_notes[-5:]:  # Last 5 notes
            if note.assessment:
                key_phrases = self._extract_key_medical_phrases(note.assessment)
                highlights.extend(key_phrases)
            
            if note.plan:
                plan_items = self._extract_plan_items(note.plan)
                highlights.extend(plan_items)
        
        # Remove duplicates and limit
        unique_highlights = list(dict.fromkeys(highlights))[:10]
        
        if unique_highlights:
            return f"Recent clinical highlights: {'; '.join(unique_highlights)}"
        else:
            return f"Recent clinical activity documented in {len(recent_notes)} notes."
    
    def _identify_risk_factors(self, emr_data: PatientEMR) -> List[str]:
        """Identify patient risk factors based on conditions, medications, and demographics."""
        risk_factors = []
        
        # Age-related risks
        age = emr_data.demographics.age
        if age >= 65:
            risk_factors.append("Advanced age (≥65 years)")
        if age >= 80:
            risk_factors.append("Very advanced age (≥80 years)")
        
        # Condition-based risks
        active_conditions = [c.condition_name.lower() for c in emr_data.conditions 
                           if c.status in [StatusEnum.ACTIVE, StatusEnum.CHRONIC]]
        
        for condition in active_conditions:
            if any(risk in condition for risk in ['diabetes', 'diabetic']):
                risk_factors.append("Diabetes mellitus")
            if any(risk in condition for risk in ['heart failure', 'cardiac']):
                risk_factors.append("Cardiovascular disease")
            if any(risk in condition for risk in ['kidney', 'renal']):
                risk_factors.append("Kidney disease")
            if any(risk in condition for risk in ['copd', 'respiratory']):
                risk_factors.append("Respiratory disease")
        
        # Medication-based risks
        active_meds = [m.medication_name.lower() for m in emr_data.medications 
                      if m.status == StatusEnum.ACTIVE]
        
        anticoagulant_count = sum(1 for med in active_meds 
                                 if any(ac in med for ac in self.medication_classes['anticoagulants']))
        if anticoagulant_count > 0:
            risk_factors.append("Anticoagulation therapy")
        
        if len(active_meds) >= 5:
            risk_factors.append("Polypharmacy (≥5 medications)")
        
        # Lab-based risks
        recent_labs = [lab for lab in emr_data.lab_results 
                      if lab.test_date >= datetime.now() - timedelta(days=90)]
        
        for lab in recent_labs:
            if 'creatinine' in lab.test_name.lower() and lab.abnormal_flag:
                risk_factors.append("Abnormal kidney function")
            if 'glucose' in lab.test_name.lower() and lab.abnormal_flag:
                risk_factors.append("Glucose control issues")
        
        return list(set(risk_factors))  # Remove duplicates
    
    def _generate_recommendations(self, emr_data: PatientEMR) -> List[str]:
        """Generate clinical recommendations based on EMR analysis."""
        recommendations = []
        
        # Medication reconciliation
        active_meds = [m for m in emr_data.medications if m.status == StatusEnum.ACTIVE]
        if len(active_meds) >= 5:
            recommendations.append("Consider medication reconciliation and deprescribing review")
        
        # Lab monitoring
        diabetes_meds = [m for m in active_meds 
                        if any(dm in m.medication_name.lower() 
                              for dm in self.medication_classes['diabetes'])]
        if diabetes_meds:
            recent_a1c = any('hemoglobin a1c' in lab.test_name.lower() or 'hba1c' in lab.test_name.lower()
                           for lab in emr_data.lab_results 
                           if lab.test_date >= datetime.now() - timedelta(days=90))
            if not recent_a1c:
                recommendations.append("Consider HbA1c monitoring for diabetes management")
        
        # Cardiovascular screening
        age = emr_data.demographics.age
        if age >= 50:
            recent_lipids = any('cholesterol' in lab.test_name.lower() or 'ldl' in lab.test_name.lower()
                              for lab in emr_data.lab_results 
                              if lab.test_date >= datetime.now() - timedelta(days=365))
            if not recent_lipids:
                recommendations.append("Consider lipid panel for cardiovascular risk assessment")
        
        # Vital signs monitoring
        recent_vitals = [v for v in emr_data.vital_signs 
                        if v.measurement_date >= datetime.now() - timedelta(days=30)]
        if recent_vitals:
            latest_vital = max(recent_vitals, key=lambda x: x.measurement_date)
            if latest_vital.systolic_bp and latest_vital.systolic_bp >= 140:
                recommendations.append("Blood pressure monitoring and management optimization")
        
        # Preventive care
        if age >= 65:
            recommendations.append("Consider annual influenza vaccination and pneumococcal vaccination")
        
        # Drug interaction screening
        if len(active_meds) >= 3:
            recommendations.append("Regular drug interaction screening recommended")
        
        return recommendations[:8]  # Limit to 8 recommendations
    
    def _identify_red_flags(self, emr_data: PatientEMR) -> List[str]:
        """Identify critical red flags requiring immediate attention."""
        red_flags = []
        
        # Critical lab values
        recent_labs = [lab for lab in emr_data.lab_results 
                      if lab.test_date >= datetime.now() - timedelta(days=7)]
        
        for lab in recent_labs:
            if lab.abnormal_flag and lab.abnormal_flag.upper() in ['CRITICAL', 'PANIC']:
                red_flags.append(f"CRITICAL LAB: {lab.test_name} - {lab.result_value}")
        
        # Critical vital signs
        recent_vitals = [v for v in emr_data.vital_signs 
                        if v.measurement_date >= datetime.now() - timedelta(days=3)]
        
        for vital in recent_vitals:
            if vital.systolic_bp and vital.systolic_bp >= 180:
                red_flags.append("HYPERTENSIVE CRISIS: Systolic BP ≥180 mmHg")
            if vital.heart_rate and (vital.heart_rate < 50 or vital.heart_rate > 120):
                red_flags.append(f"ABNORMAL HEART RATE: {vital.heart_rate} bpm")
            if vital.oxygen_saturation and vital.oxygen_saturation < 90:
                red_flags.append(f"LOW OXYGEN SATURATION: {vital.oxygen_saturation}%")
            if vital.temperature and vital.temperature >= 101.5:
                red_flags.append(f"HIGH FEVER: {vital.temperature}°F")
        
        # Drug interaction alerts
        active_meds = [m for m in emr_data.medications if m.status == StatusEnum.ACTIVE]
        interaction_alerts = self._check_critical_drug_interactions(active_meds)
        red_flags.extend(interaction_alerts)
        
        # Allergy alerts
        for med in active_meds:
            for allergy in emr_data.allergies:
                if (allergy.status == StatusEnum.ACTIVE and 
                    allergy.allergy_type.lower() == 'drug' and
                    allergy.allergen.lower() in med.medication_name.lower()):
                    red_flags.append(f"ALLERGY ALERT: {med.medication_name} vs {allergy.allergen}")
        
        return red_flags[:5]  # Limit to 5 most critical
    
    def _generate_care_coordination_notes(self, emr_data: PatientEMR) -> str:
        """Generate care coordination recommendations."""
        coordination_notes = []
        
        # Identify specialists needed
        active_conditions = [c.condition_name.lower() for c in emr_data.conditions 
                           if c.status in [StatusEnum.ACTIVE, StatusEnum.CHRONIC]]
        
        specialist_needs = []
        if any('diabetes' in condition for condition in active_conditions):
            specialist_needs.append("Endocrinology consultation for diabetes management")
        if any('heart' in condition or 'cardiac' in condition for condition in active_conditions):
            specialist_needs.append("Cardiology follow-up recommended")
        if any('kidney' in condition or 'renal' in condition for condition in active_conditions):
            specialist_needs.append("Nephrology consultation advised")
        
        if specialist_needs:
            coordination_notes.append(f"Specialist referrals: {'; '.join(specialist_needs)}")
        
        # Care transitions
        recent_procedures = [p for p in emr_data.procedures 
                           if p.procedure_date >= datetime.now() - timedelta(days=30)]
        if recent_procedures:
            coordination_notes.append("Recent procedures require post-procedure follow-up coordination")
        
        # Medication management
        active_meds = [m for m in emr_data.medications if m.status == StatusEnum.ACTIVE]
        if len(active_meds) >= 5:
            coordination_notes.append("Pharmacist consultation recommended for medication review")
        
        # Care team communication
        coordination_notes.append("Regular primary care follow-up with care team communication")
        
        return ". ".join(coordination_notes) + "." if coordination_notes else "Standard care coordination protocols apply."
    
    # Helper methods for clinical assessments
    
    def _classify_medication(self, medication_name: str) -> Optional[str]:
        """Classify medication into therapeutic class."""
        for med_class, medications in self.medication_classes.items():
            if any(med in medication_name for med in medications):
                return med_class
        return None
    
    def _check_drug_interactions(self, medications: List[Medication]) -> List[str]:
        """Check for potential drug interactions."""
        interactions = []
        med_names = [m.medication_name.lower() for m in medications]
        
        # Simple interaction checking (in production, use comprehensive drug database)
        if 'warfarin' in ' '.join(med_names) and any('aspirin' in name for name in med_names):
            interactions.append("Warfarin + Aspirin: Increased bleeding risk")
        
        if 'digoxin' in ' '.join(med_names) and any('furosemide' in name for name in med_names):
            interactions.append("Digoxin + Furosemide: Monitor potassium levels")
        
        return interactions
    
    def _check_critical_drug_interactions(self, medications: List[Medication]) -> List[str]:
        """Check for critical drug interactions requiring immediate attention."""
        critical_interactions = []
        med_names = [m.medication_name.lower() for m in medications]
        
        # High-risk combinations
        anticoagulants = [name for name in med_names if any(ac in name for ac in self.medication_classes['anticoagulants'])]
        if len(anticoagulants) > 1:
            critical_interactions.append(f"MULTIPLE ANTICOAGULANTS: {', '.join(anticoagulants)}")
        
        return critical_interactions
    
    def _assess_blood_pressure(self, systolic: int, diastolic: int) -> str:
        """Assess blood pressure status."""
        if systolic >= 180 or diastolic >= 120:
            return "Hypertensive Crisis"
        elif systolic >= 140 or diastolic >= 90:
            return "Hypertensive"
        elif systolic >= 130 or diastolic >= 80:
            return "Elevated"
        else:
            return "Normal"
    
    def _assess_heart_rate(self, hr: int) -> str:
        """Assess heart rate status."""
        if hr < 60:
            return "Bradycardic"
        elif hr > 100:
            return "Tachycardic"
        else:
            return "Normal"
    
    def _assess_temperature(self, temp: float) -> str:
        """Assess temperature status."""
        if temp >= 100.4:
            return "Febrile"
        elif temp < 96.0:
            return "Hypothermic"
        else:
            return "Normal"
    
    def _assess_oxygen_saturation(self, o2_sat: float) -> str:
        """Assess oxygen saturation status."""
        if o2_sat < 90:
            return "Critical"
        elif o2_sat < 95:
            return "Low"
        else:
            return "Normal"
    
    def _assess_bmi(self, bmi: float) -> str:
        """Assess BMI status."""
        if bmi < 18.5:
            return "Underweight"
        elif bmi < 25:
            return "Normal"
        elif bmi < 30:
            return "Overweight"
        else:
            return "Obese"
    
    def _identify_high_risk_conditions(self, conditions: List[Condition]) -> List[str]:
        """Identify high-risk medical conditions."""
        high_risk = []
        condition_names = [c.condition_name.lower() for c in conditions]
        
        for category, risk_conditions in self.high_risk_conditions.items():
            for risk_condition in risk_conditions:
                if any(risk_condition in name for name in condition_names):
                    high_risk.append(risk_condition.title())
        
        return list(set(high_risk))
    
    def _analyze_lab_trends(self, lab_results: List[LabResult]) -> str:
        """Analyze trends in laboratory results."""
        # Group labs by test name
        lab_groups = defaultdict(list)
        for lab in lab_results:
            lab_groups[lab.test_name.lower()].append(lab)
        
        trends = []
        for test_name, labs in lab_groups.items():
            if len(labs) >= 2:
                # Sort by date
                sorted_labs = sorted(labs, key=lambda x: x.test_date)
                recent = sorted_labs[-2:]
                
                # Try to analyze numeric trends
                try:
                    values = [float(lab.result_value) for lab in recent]
                    if len(values) == 2:
                        if values[1] > values[0] * 1.1:  # 10% increase
                            trends.append(f"{test_name.title()} trending up")
                        elif values[1] < values[0] * 0.9:  # 10% decrease
                            trends.append(f"{test_name.title()} trending down")
                except ValueError:
                    continue
        
        return f"Lab trends: {'; '.join(trends[:3])}" if trends else ""
    
    def _analyze_vital_trends(self, vital_signs: List[VitalSigns]) -> str:
        """Analyze trends in vital signs."""
        if len(vital_signs) < 2:
            return ""
        
        sorted_vitals = sorted(vital_signs, key=lambda x: x.measurement_date)
        trends = []
        
        # Blood pressure trend
        bp_values = [(v.systolic_bp, v.diastolic_bp) for v in sorted_vitals 
                     if v.systolic_bp and v.diastolic_bp]
        if len(bp_values) >= 2:
            if bp_values[-1][0] > bp_values[-2][0] + 10:
                trends.append("BP trending up")
            elif bp_values[-1][0] < bp_values[-2][0] - 10:
                trends.append("BP trending down")
        
        # Weight trend
        weights = [v.weight for v in sorted_vitals if v.weight]
        if len(weights) >= 2:
            if weights[-1] > weights[-2] + 2:  # 2 kg increase
                trends.append("Weight increasing")
            elif weights[-1] < weights[-2] - 2:  # 2 kg decrease
                trends.append("Weight decreasing")
        
        return f"Vital trends: {'; '.join(trends)}" if trends else ""
    
    def _extract_key_medical_phrases(self, text: str) -> List[str]:
        """Extract key medical phrases from clinical text."""
        if not text or not self.nlp:
            return []
        
        # Simple keyword extraction for now
        medical_keywords = [
            'stable', 'improved', 'worsened', 'acute', 'chronic', 'severe',
            'mild', 'moderate', 'critical', 'urgent', 'follow-up', 'monitor'
        ]
        
        phrases = []
        text_lower = text.lower()
        sentences = text.split('.')
        
        for sentence in sentences[:5]:  # First 5 sentences
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in medical_keywords):
                if len(sentence) < 100:  # Keep phrases concise
                    phrases.append(sentence)
        
        return phrases[:3]  # Limit to 3 key phrases
    
    def _extract_plan_items(self, plan_text: str) -> List[str]:
        """Extract actionable items from treatment plan."""
        if not plan_text:
            return []
        
        plan_items = []
        lines = plan_text.split('\n')
        
        for line in lines[:5]:  # First 5 lines
            line = line.strip()
            if line and any(indicator in line.lower() for indicator in ['continue', 'start', 'stop', 'monitor', 'follow-up']):
                if len(line) < 80:  # Keep items concise
                    plan_items.append(line)
        
        return plan_items[:3]  # Limit to 3 plan items
    
    def _calculate_confidence_score(self, emr_data: PatientEMR) -> float:
        """Calculate confidence score based on data quality and completeness."""
        score_components = []
        
        # Demographics completeness
        demo_fields = [emr_data.demographics.first_name, emr_data.demographics.last_name,
                      emr_data.demographics.date_of_birth, emr_data.demographics.gender]
        demo_score = sum(1 for field in demo_fields if field) / len(demo_fields)
        score_components.append(demo_score * 0.1)
        
        # Recent data availability
        recent_cutoff = datetime.now() - timedelta(days=90)
        
        recent_labs = len([lab for lab in emr_data.lab_results if lab.test_date >= recent_cutoff])
        recent_vitals = len([vital for vital in emr_data.vital_signs if vital.measurement_date >= recent_cutoff])
        recent_notes = len([note for note in emr_data.clinical_notes if note.note_date >= recent_cutoff])
        
        # Score based on recent data
        data_recency_score = min(1.0, (recent_labs * 0.1 + recent_vitals * 0.05 + recent_notes * 0.1))
        score_components.append(data_recency_score * 0.4)
        
        # Data consistency
        consistency_score = 1.0  # Simplified - would check for contradictions in real implementation
        score_components.append(consistency_score * 0.3)
        
        # Clinical detail level
        detail_score = min(1.0, len(emr_data.conditions) * 0.1 + len(emr_data.medications) * 0.05)
        score_components.append(detail_score * 0.2)
        
        return min(1.0, sum(score_components))
    
    def _calculate_data_completeness_score(self, emr_data: PatientEMR) -> float:
        """Calculate data completeness score."""
        total_fields = 8  # Key EMR components
        completed_fields = 0
        
        # Check presence of key data types
        if emr_data.demographics:
            completed_fields += 1
        if emr_data.conditions:
            completed_fields += 1
        if emr_data.medications:
            completed_fields += 1
        if emr_data.lab_results:
            completed_fields += 1
        if emr_data.vital_signs:
            completed_fields += 1
        if emr_data.clinical_notes:
            completed_fields += 1
        if emr_data.allergies:
            completed_fields += 1
        if emr_data.procedures:
            completed_fields += 1
        
        return completed_fields / total_fields