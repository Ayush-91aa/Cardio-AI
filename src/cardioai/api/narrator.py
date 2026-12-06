"""
CardioAI - Plain-Language Clinical Narrator & Grounded Chat Engine
===================================================================
Translates technical 12-lead ECG model outputs (1D-ResNet probabilities,
SQI metrics, Image Quality Gate, and coronary territory attributions) into
clear, easy-to-understand explanations for everyday users — in both
Simple English and Hinglish — without inventing unverified medical claims.
"""

from typing import Any, Dict, List, Optional


DISEASE_PLAIN_NAMES = {
    "MI": {
        "en": "Heart Attack / Infarction Pattern (MI)",
        "hinglish": "Heart Attack / Nas Blockage Pattern (MI)",
        "explain_en": "signs of reduced blood flow or past/current heart muscle injury",
        "explain_hinglish": "dil ki muscle me khoon ki kami ya heart attack se milta-julta pattern",
    },
    "STTC": {
        "en": "Oxygen / ST-T Wave Stress (STTC)",
        "hinglish": "Heart Strain / ST-T Changes (STTC)",
        "explain_en": "changes in how the heart muscle relaxes and recharges between beats",
        "explain_hinglish": "dil ki dhadkan ke recharge phase (ST-T wave) me stress ya badlaav",
    },
    "CD": {
        "en": "Electrical Wiring / Block (CD)",
        "hinglish": "Electrical Signal Block (CD)",
        "explain_en": "a delay or block in how electrical signals travel across the heart",
        "explain_hinglish": "dil ke andar electrical current ke rasta chalne me rukawat ya delay",
    },
    "HYP": {
        "en": "Heart Muscle Thickening (HYP)",
        "hinglish": "Heart Wall Motai / Enlargement (HYP)",
        "explain_en": "signs that a heart chamber wall may be thickened or enlarged",
        "explain_hinglish": "dil ki deewar (chamber) ka size ya motai badhne ka sanket",
    },
}

TERRITORY_PLAIN = {
    "Anterior (LAD)": {
        "en": "Front wall of the heart (Leads V1–V4)",
        "hinglish": "Dil ka saamne wala hissa — Front Wall (Leads V1–V4)",
    },
    "Inferior (RCA/LCx)": {
        "en": "Bottom wall of the heart (Leads II, III, aVF)",
        "hinglish": "Dil ka neeche wala hissa — Bottom Wall (Leads II, III, aVF)",
    },
    "Lateral (LCx)": {
        "en": "Left side wall of the heart (Leads I, aVL, V5–V6)",
        "hinglish": "Dil ka baayein side wala hissa — Side Wall (Leads I, aVL, V5–V6)",
    },
    "Reference": {
        "en": "Reference lead (aVR)",
        "hinglish": "Reference angle (Lead aVR)",
    },
}


def build_plain_narrative(payload: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
    """
    Generates a clear, conversational Gemini-style summary from a diagnosis payload.
    Supports language='en' (Simple English) or language='hinglish'.
    """
    lang = "hinglish" if str(language).lower().startswith("hin") else "en"
    status = payload.get("status", "")
    iq = payload.get("image_quality")
    sqi = payload.get("signal_quality")
    assessments = payload.get("assessments") or {}
    detected = payload.get("detected_conditions") or []
    pe = payload.get("primary_explanation") or {}

    bullets: List[str] = []

    # Case 1: Photo rejected before running AI
    if status == "REJECTED_POOR_IMAGE" and iq:
        reasons = iq.get("rejection_reasons") or ["Image clarity was too low."]
        if lang == "hinglish":
            headline = "Yeh ECG photo sahi se read nahi ho paayi — kripya ek saaf photo dubara lein."
            intro = (
                "Maine aapki photo ko AI model par bhejne se pehle quality check kiya, "
                "lekin photo me kuch dikkatein hain jinki wajah se galat result aa sakta tha:"
            )
            tips = "Sahi photo ke liye: ECG paper ko seedha table par rakhein, upar se bright light me bina shadow aur bina hilaye seedhi photo lein."
        else:
            headline = "I couldn't read this ECG photo clearly — please retake a sharper photo."
            intro = (
                "Before running the medical AI, I checked the photo quality to prevent wrong predictions. "
                "Here is what went wrong:"
            )
            tips = "Tip for a good photo: Place the ECG sheet flat under bright, even light and hold your camera steady directly above it."

        return {
            "language": lang,
            "headline": headline,
            "summary": intro,
            "bullets": reasons,
            "next_step": tips,
            "disclaimer": (
                "CardioAI sirf educational research prototype hai, doctor ka replacement nahi."
                if lang == "hinglish"
                else "CardioAI is an educational research prototype and not a substitute for a qualified doctor."
            ),
        }

    # Case 2: Signal quality too poor -> Abstained
    if status == "ABSTAINED_POOR_QUALITY":
        issues = (sqi or {}).get("issues_detected") or (sqi or {}).get("warnings") or ["Weak or noisy ECG signal."]
        sqi_pct = round(((sqi or {}).get("sqi_score") or 0) * 100)
        if lang == "hinglish":
            headline = f"Signal quality kamzor hai ({sqi_pct}%) — is par bharosa karna safe nahi hai."
            intro = "ECG signal me kaafi noise ya disconnected lead dikhi, isliye AI ne galat guess karne ki jagah rukna behtar samjha."
            next_step = "Kripya electrodes/leads check karke dobara clean ECG record ya upload karein."
        else:
            headline = f"The ECG signal is too noisy or incomplete ({sqi_pct}% quality) for a safe reading."
            intro = "To avoid giving a misleading prediction, the AI paused because of signal quality issues:"
            next_step = "Please check lead connections and upload a cleaner ECG recording."

        return {
            "language": lang,
            "headline": headline,
            "summary": intro,
            "bullets": issues,
            "next_step": next_step,
            "disclaimer": (
                "CardioAI sirf research tool hai. Kisi bhi symptom (seene me dard, saans phoolna) me turant doctor se milein."
                if lang == "hinglish"
                else "CardioAI is a research prototype. Seek immediate medical care if experiencing chest pain or shortness of breath."
            ),
        }

    # Case 3: Valid diagnosis ready (Normal, Detected, or Uncertain/Borderline)
    sqi_pct = round(((sqi or {}).get("sqi_score") or 0) * 100)
    dom_terr = pe.get("dominant_territory", "")
    dom_terr_plain = TERRITORY_PLAIN.get(dom_terr, {}).get(lang, dom_terr)
    top_leads = ", ".join(pe.get("top_leads") or [])

    if "NORM" in detected:
        if lang == "hinglish":
            headline = "Achi khabar: Is ECG me koi badi bimari ka pattern nahi mila (Normal lag raha hai)."
            summary = (
                f"Aapka ECG signal bilkul saaf hai ({sqi_pct}% quality). Maine 4 alag AI specialists se check karwaya — "
                "Heart Attack (MI), ST-T Stress, Electrical Block, aur Chamber Thickening sabhi normal range me hain."
            )
            next_step = "Phir bhi agar aapko koi takleef (seene me dard, chakkar, ghabrahat) ho toh doctor ko zaroor dikhayein."
        else:
            headline = "Good news: No major heart abnormality patterns were detected (Looks Normal)."
            summary = (
                f"Your ECG signal quality is {sqi_pct}%. All four AI specialists checked for heart attack patterns, "
                "ST-T strain, electrical conduction blocks, and heart wall thickening — all came back clear."
            )
            next_step = "Even with a normal AI check, always review your ECG with a doctor if you have any symptoms."
    elif status == "UNCERTAIN_BORDERLINE":
        if lang == "hinglish":
            headline = "Kuch halka ya borderline pattern dikha hai — Doctor se confirm karwana zaroori hai."
            summary = (
                f"Signal quality {sqi_pct}% hai. AI ko kuch signals border ke paas dikhe hain jo poori tarah clear nahi hain, "
                "isliye bina doctor ke is par final decision lena sahi nahi hoga."
            )
            next_step = "Is ECG ko aur neeche diye gaye highlighted leads ko apne doctor ke saath share karein."
        else:
            headline = "Borderline pattern found — a doctor's review is recommended."
            summary = (
                f"Signal quality is {sqi_pct}%. The AI noticed mild or borderline changes close to its decision threshold, "
                "so it cannot give a definitive yes/no on its own."
            )
            next_step = "Please share this ECG and the highlighted leads below with a physician."
    else:
        pos_names = [DISEASE_PLAIN_NAMES.get(d, {}).get(lang, d) for d in detected]
        if lang == "hinglish":
            headline = "Dhyan dein: ECG me kuch abnormal patterns mile hain — Doctor ko dikhana zaroori hai."
            summary = (
                f"Signal quality {sqi_pct}% hai. Hamare AI specialists ne is ECG me in patterns ki taraf ishara kiya hai: "
                + ", ".join(pos_names)
                + "."
            )
            if dom_terr_plain and top_leads:
                summary += f" Sabse zyada badlaav {dom_terr_plain} me dikha hai (khaas kar Leads {top_leads})."
            next_step = "Ghabrayein nahi, lekin is report ko lekar jaldi kisi cardiologist ya physician se milkar clinical checkup karwayein."
        else:
            headline = "Attention needed: Abnormal ECG patterns were detected — please consult a doctor."
            summary = (
                f"Signal quality is {sqi_pct}%. Our AI specialists detected patterns matching: "
                + ", ".join(pos_names)
                + "."
            )
            if dom_terr_plain and top_leads:
                summary += f" The strongest changes appeared in the {dom_terr_plain} (especially Leads {top_leads})."
            next_step = "Please consult a qualified doctor or cardiologist promptly for proper clinical confirmation."

    # Plain-language bullet breakdown for each of the 4 specialists
    for dis in ["MI", "STTC", "CD", "HYP"]:
        a = assessments.get(dis)
        if not a:
            continue
        pct = round(a["probability"] * 100)
        info = DISEASE_PLAIN_NAMES.get(dis, {})
        title = info.get(lang, dis)
        desc = info.get("explain_hinglish" if lang == "hinglish" else "explain_en", "")
        if a["is_positive"]:
            status_txt = f"Detected ({pct}%)" if lang == "en" else f"Pattern Mila ({pct}%)"
        elif a["risk_category"] == "Moderate / Borderline":
            status_txt = f"Borderline ({pct}%)" if lang == "en" else f"Halka Sanket ({pct}%)"
        else:
            status_txt = f"Clear / Low ({pct}%)" if lang == "en" else f"Normal / Kam ({pct}%)"
        bullets.append(f"{title}: {status_txt} — checks for {desc}." if lang == "en" else f"{title}: {status_txt} — yeh {desc} check karta hai.")

    if iq and iq.get("warnings"):
        bullets.extend(iq["warnings"])
    if sqi and sqi.get("warnings"):
        bullets.extend(sqi["warnings"])

    return {
        "language": lang,
        "headline": headline,
        "summary": summary,
        "bullets": bullets,
        "next_step": next_step,
        "disclaimer": (
            "Note: CardioAI ek AI research tool hai — yeh emergency medical diagnosis nahi karta."
            if lang == "hinglish"
            else "Note: CardioAI is a research prototype and does not provide a medical diagnosis."
        ),
    }


def answer_followup_question(
    question: str,
    payload: Optional[Dict[str, Any]],
    language: str = "en",
) -> str:
    """
    Answers user follow-up questions strictly grounded in the current ECG analysis payload.
    """
    lang = "hinglish" if str(language).lower().startswith("hin") else "en"
    q = (question or "").strip().lower()

    if not payload or not payload.get("assessments"):
        if payload and payload.get("status") == "REJECTED_POOR_IMAGE":
            reasons = "; ".join(payload.get("image_quality", {}).get("rejection_reasons", []))
            return (
                f"Pichhli photo reject ho gayi thi kyunki: {reasons}. Ek saaf, seedhi aur bright photo upload karein."
                if lang == "hinglish"
                else f"The previous photo was rejected because: {reasons}. Please upload a sharp, well-lit, flat photo."
            )
        return (
            "Abhi koi ECG analyze nahi hua hai. Neeche '+' button dabakar apna ECG photo ya file upload karein, ya upar kisi sample par click karein!"
            if lang == "hinglish"
            else "No ECG has been analyzed yet. Click '+' below to upload an ECG photo or file, or choose a sample!"
        )

    assessments = payload.get("assessments", {})
    sqi = payload.get("signal_quality") or {}
    pe = payload.get("primary_explanation") or {}
    detected = payload.get("detected_conditions") or []

    # 1. Questions about leads / heart region / graph
    if any(k in q for k in ["lead", "graph", "hissa", "part", "artery", "territory", "red", "gold", "focus"]):
        dom = pe.get("dominant_territory", "Unknown")
        dom_plain = TERRITORY_PLAIN.get(dom, {}).get(lang, dom)
        leads = ", ".join(pe.get("top_leads") or [])
        if lang == "hinglish":
            return (
                f"AI ne sabse zyada dhyan **{dom_plain}** par diya hai (top leads: **{leads}**). "
                "Neeche graph me jin boxes par **Gold border (★)** hai woh sabse important leads hain, "
                "aur unke andar **Red vertical pattiyan** dikhati hain ki kis dhadkan (heartbeat) par AI ne focus kiya."
            )
        return (
            f"The AI focused most strongly on the **{dom_plain}** (top leads: **{leads}**). "
            "In the ECG chart below, boxes with a **gold border (★)** are the most influential leads, "
            "and the **red vertical bands** show the exact heartbeats the 1D-CNN model paid attention to."
        )

    # 2. Questions about quality / noise / SQI
    if any(k in q for k in ["quality", "sqi", "noise", "blur", "saaf", "clear", "photo"]):
        sqi_pct = round((sqi.get("sqi_score") or 0) * 100)
        grade = sqi.get("grade", "N/A")
        warns = sqi.get("warnings") or []
        if lang == "hinglish":
            extra = f" Warnings: {'; '.join(warns)}" if warns else " Koi bada noise artifact nahi mila."
            return f"Is ECG signal ki quality **{sqi_pct}% ({grade})** hai.{extra}"
        extra = f" Warnings: {'; '.join(warns)}" if warns else " No major noise artifacts were detected."
        return f"The ECG signal quality score is **{sqi_pct}% ({grade})**.{extra}"

    # 3. Questions about doctor / what to do next
    if any(k in q for k in ["doctor", "kya karu", "what to do", "next", "hospital", "emergency", "medicine", "dawai"]):
        if lang == "hinglish":
            return (
                "Main ek AI hoon isliye dawai ya final diagnosis nahi de sakta. "
                "Agar aapko seene me dard, bhari-pan, pasina, ya saans lene me dikkat ho toh turant emergency doctor ke paas jaayein. "
                "Warna apna asli ECG printout lekar cardiologist ko dikhayein aur unhe batayein ki AI screening me kya dikha."
            )
        return (
            "As an AI research tool, I cannot prescribe medicine or confirm a diagnosis. "
            "If you have chest pain, pressure, sweating, or shortness of breath, seek emergency medical care immediately. "
            "Otherwise, share your original ECG printout with a doctor or cardiologist for clinical confirmation."
        )

    # 4. General summary / "kya problem hai" / "meaning"
    nar = build_plain_narrative(payload, language=lang)
    return f"{nar['headline']}\n\n{nar['summary']}\n\n{nar['next_step']}"
