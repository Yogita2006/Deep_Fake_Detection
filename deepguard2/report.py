"""Report generation for DeepGuard 2.0.

Gemini never sees the image in either mode (the original never sent it
either), so it cannot make visual findings. The enhanced report therefore
gives Gemini only measured numbers and asks it to explain them; the "key
indicator" scores shown in the charts are those measurements, never values
written by the language model and never random numbers.

If Gemini is not configured or fails, a plain report is written from the same
numbers, and the classification is returned regardless.
"""
import logging
import os
import random
import re

log = logging.getLogger(__name__)
LEGACY_CATEGORIES = ['Image Quality', 'Facial Inconsistencies', 'Background Anomalies',
                     'Lighting Irregularities', 'Temporal Consistency']


def gemini_model_name():
    return os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite')


def call_gemini(prompt, timeout_s=30):
    """Return (text, None) or (None, reason). Tries the google-genai SDK, then google-generativeai."""
    key = os.environ.get('GEMINI_API_KEY')
    if not key:
        return None, 'GEMINI_API_KEY is not set'
    try:
        from google import genai  # google-genai (current SDK)
        client = genai.Client(api_key=key, http_options={'timeout': timeout_s * 1000})
        r = client.models.generate_content(model=gemini_model_name(), contents=prompt)
        return (r.text or '').strip() or None, None if r.text else 'empty response'
    except ImportError:
        pass
    except Exception as e:  # network, quota, model name ...
        log.warning('Gemini (google-genai) failed: %s', e)
        return None, 'Gemini request failed: %s' % type(e).__name__
    try:
        import google.generativeai as legacy_genai  # the SDK the original app used
        legacy_genai.configure(api_key=key)
        r = legacy_genai.GenerativeModel(gemini_model_name()).generate_content(prompt)
        return r.text, None
    except ImportError:
        return None, 'no Gemini SDK installed'
    except Exception as e:
        log.warning('Gemini (google-generativeai) failed: %s', e)
        return None, 'Gemini request failed: %s' % type(e).__name__


# ---------------------------------------------------------------- legacy mode
def legacy_prompt(is_deepfake, confidence, is_video=False):
    """The original prompt, word for word."""
    media_type = "video" if is_video else "image"
    classification = "deepfake" if is_deepfake else "real"
    confidence_percentage = confidence * 100
    return f"""Generate a detailed report on a deepfake detection analysis for a{'n' if media_type[0] in 'aeiou' else ''} {media_type}. The {media_type} was classified as {classification} with a confidence score of {confidence_percentage:.2f}%.

Please structure the report as follows, using the exact headings provided:

Introduction
Briefly describe the classification result and the confidence score.

Summary of Findings
- Confidence Score: [Insert score]
- List key factors influencing the score
- Mention any notable observations

Confidence Analysis
- Confidence Score Explanation:
  Explain what the score means in this context.
- Factors Affecting the Score:
  List and briefly describe factors that influence the confidence score.

Key Indicators
- Image Quality: [Score between 0 and 1]
- Facial Inconsistencies: [Score between 0 and 1]
- Background Anomalies: [Score between 0 and 1]
- Lighting Irregularities: [Score between 0 and 1]
{'- Temporal Consistency: [Score between 0 and 1]' if is_video else ''}

Interpretation
Provide insights on what these indicators suggest about the {media_type}'s authenticity.

Please ensure the report is clear, coherent, and maintains a professional tone. Use bulleted lists where appropriate for better readability."""


def legacy_extract_scores(report):
    """The original parser, unchanged (it misses '**Image Quality:** 0.65')."""
    scores = {}
    for line in report.split('\n'):
        for category in LEGACY_CATEGORIES:
            if category in line and ':' in line:
                try:
                    scores[category] = float(line.split(':')[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
    return scores


def extract_scores(report):
    """Corrected parser: ignores markdown emphasis and accepts 0.65, 65% or 0.65/1."""
    scores = {}
    for raw in report.split('\n'):
        line = raw.replace('*', '').replace('_', ' ')
        for category in LEGACY_CATEGORIES:
            m = re.search(re.escape(category) + r'\s*:\s*([0-9]*\.?[0-9]+)\s*(%|/\s*1(?:\.0)?)?', line, re.I)
            if m:
                v = float(m.group(1))
                if m.group(2) and m.group(2).strip() == '%':
                    v /= 100.0
                if 0.0 <= v <= 1.0:
                    scores[category] = v
    return scores


def legacy_report(is_deepfake, confidence, is_video=False, rng=random):
    """Original behaviour: Gemini report; if no scores parse, RANDOM scores (labelled as such)."""
    text, err = call_gemini(legacy_prompt(is_deepfake, confidence, is_video))
    scores = legacy_extract_scores(text) if text else {}
    source = 'gemini_text'
    if not scores:
        source = 'random_fallback'
        scores = {'Image Quality': round(rng.uniform(0.7, 1.0), 2),
                  'Facial Inconsistencies': round(rng.uniform(0, 0.3), 2),
                  'Background Anomalies': round(rng.uniform(0, 0.3), 2),
                  'Lighting Irregularities': round(rng.uniform(0, 0.3), 2)}
        if is_video:
            scores['Temporal Consistency'] = round(rng.uniform(0.7, 1.0), 2)
    if text is None:
        text = 'Report unavailable (%s). The classification above is unaffected.' % err
    return text, scores, source


# -------------------------------------------------------------- enhanced mode
def enhanced_prompt(result):
    lines = ['%s: %s' % (k, v) for k, v in result['measurements'].items()]
    return (
        "You are writing a short technical note for a deepfake-detection result. You have NOT seen the "
        "image or video and must not describe its content, faces, lighting, backgrounds or any visual "
        "artefact. Explain only the measurements below, what each branch measures, how far they agree, "
        "and how reliable the result is given the warnings. Use plain language, at most 220 words, "
        "headings: Result, What the branches measured, Reliability.\n\n"
        "Final decision: %s, calibrated probability of fake %.3f (decision threshold %.2f).\n"
        "Measurements:\n%s\nWarnings: %s\n" % (
            result['label'], result['probability_fake'], result['threshold'], '\n'.join(lines),
            '; '.join(result['warnings']) or 'none'))


def fallback_text(result, reason):
    parts = ['Result: %s (calibrated probability of fake %.1f%%).' % (result['label'], 100 * result['probability_fake'])]
    for k, v in result['measurements'].items():
        parts.append('- %s: %s' % (k, v))
    if result['warnings']:
        parts.append('Warnings: ' + '; '.join(result['warnings']))
    parts.append('(Written without Gemini: %s.)' % reason)
    return '\n'.join(parts)


def enhanced_report(result, use_gemini=True):
    if use_gemini:
        text, err = call_gemini(enhanced_prompt(result))
        if text:
            return text, 'gemini'
    else:
        err = 'disabled'
    return fallback_text(result, err), 'fallback'
