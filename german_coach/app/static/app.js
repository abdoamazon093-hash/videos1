/**
 * German Coach - Phase 4B Frontend Controller
 * Complete 6-Section Architecture, SQLite Caching, Word Inspector, Smart Debounce,
 * Persistent Clips & Turns, and Client-Side Word (.docx) Generator.
 */

(function () {
  'use strict';

  // ============================================================================
  // Application State
  // ============================================================================
  const state = {
    level: 'B2',
    tone: localStorage.getItem('coach_tone') || 'du', // 'du' | 'Sie'
    activeSec3Tab: ['fast', 'direct', 'native'].includes(localStorage.getItem('coach_sec3_tab'))
      ? localStorage.getItem('coach_sec3_tab')
      : 'fast', // 'fast' | 'direct' | 'native'
    inputMode: ['correct', 'de-ar', 'ar-de'].includes(localStorage.getItem('coach_input_mode'))
      ? localStorage.getItem('coach_input_mode')
      : 'correct', // 'correct' | 'de-ar' | 'ar-de'
    micEngine: 'browser',
    directTransTimer: null,
    directTransAbortController: null,
    directTransInFlightKey: '',
    lastTranslatedKey: '',
    lastDirectTranslation: null,
    speechResultOffset: 0,
    turnSubmittedForCurrentBuffer: false,
    pendingVoiceCue: null,
    voiceCueAudioCtx: null,
    micSessionId: 0,
    micSessionDelayTimer: null,
    lastVoiceCmdTimestamp: 0,
    sec4Filter: 'all', // 'all' | 'logic_l1' | 'grammar' | 'style'
    fastResult: null,
    fullLoadedKey: '',
    sec2Expanded: false,
    speechRate: 1.0,
    isRecording: false,
    activeMicLang: null, // 'de-DE' | 'ar-EG'
    recognition: null,
    silenceTimer: null,
    silenceDelayMs: [900, 1200, 1800].includes(parseInt(localStorage.getItem('coach_silence_ms') || '1200', 10))
      ? parseInt(localStorage.getItem('coach_silence_ms'), 10)
      : 1200, // 1.2s default silence debounce before auto-correcting speech
    correctionRequestId: 0, // Sequence ID to drop obsolete/stale in-flight responses
    micSilenceAutoStopTimer: null,
    lastSpeechTimestamp: 0,
    typingTimer: null,
    currentAbortController: null,
    detailsAbortController: null,
    currentWordData: null,
    lastCorrection: null,
    lastSubmittedText: '',
    accumulatedSpeech: '',
    lastProcessedLength: 0,
    sessionPassages: [], // Array of { original, originalHtml, corrected, arabic, replacements, radarRules, summaryAr, isCorrect }
    sessionSentences: 0,
    sessionErrors: 0,
    sessionCorrect: 0,
    isTtsSpeaking: false,
    autoCorrectEnabled: true,
    continuousMicEnabled: true,
    autoTtsEnabled: false, // Default OFF: do NOT read text automatically
    autoSaveTurnEnabled: false,
    deletedTurnsCache: [],
    clipsCount: 0,
    clipsFilter: 'all',
    clipsList: [],
    micRestartTimer: null,
    audioContext: null,
    audioAnalyser: null,
    audioStream: null,
    audioAnimFrame: null,
  };

  // ============================================================================
  // DOM Elements
  // ============================================================================
  const levelSelect = document.getElementById('level-select');
  const toneSelect = document.getElementById('tone-select');
  const latencyIndicator = document.getElementById('latency-indicator');
  const clipsCountBadge = document.getElementById('clips-count-badge');
  const micNotice = document.getElementById('mic-notice');
  const micNoticeClose = document.getElementById('mic-notice-close');

  // Section 1
  const modeTabCorrect = document.getElementById('mode-tab-correct');
  const modeTabDeAr = document.getElementById('mode-tab-de-ar');
  const modeTabArDe = document.getElementById('mode-tab-ar-de');
  const directTranslateCard = document.getElementById('direct-translate-card');
  const directTransMeta = document.getElementById('direct-trans-meta');
  const directTransResult = document.getElementById('direct-trans-result');
  const btnDirectSpeak = document.getElementById('btn-direct-speak');
  const btnDirectCopy = document.getElementById('btn-direct-copy');
  const btnDirectClip = document.getElementById('btn-direct-clip');
  const btnDirectBridge = document.getElementById('btn-direct-bridge');
  const mainInput = document.getElementById('main-input');
  const btnMicDe = document.getElementById('btn-mic-de');
  const btnMicAr = document.getElementById('btn-mic-ar');
  const btnMicStop = document.getElementById('btn-mic-stop');
  const micVolumeMeter = document.getElementById('mic-volume-meter');
  const micVolumeBar = document.getElementById('mic-volume-bar');
  const micHeardPill = document.getElementById('mic-heard-pill');
  const btnClearInput = document.getElementById('btn-clear-input');
  const btnCopyInput = document.getElementById('btn-copy-input');
  const btnSaveAsTurn = document.getElementById('btn-save-as-turn');
  const btnSubmitCorrect = document.getElementById('btn-submit-correct');
  const spinnerCorrect = document.getElementById('spinner-correct');
  const btnStopSpeech = document.getElementById('btn-stop-speech');

  // Drawer Checkbox Controls (hidden inside ☰ menu)
  const chkAutoCorrect = document.getElementById('chk-auto-correct');
  const chkContinuousMic = document.getElementById('chk-continuous-mic');
  const chkAutoTts = document.getElementById('chk-auto-tts');

  // Section 2
  const sec2Section = document.getElementById('sec-2');
  const sec2ToggleHeader = document.getElementById('sec2-toggle-header');
  const sec2CollapsibleBody = document.getElementById('sec2-collapsible-body');
  const sec2ErrorCountBadge = document.getElementById('sec2-error-count-badge');
  const sec2CollapseChevron = document.getElementById('sec2-collapse-chevron');
  const originalDiffBox = document.getElementById('original-diff-box');
  const summaryArBox = document.getElementById('summary-ar-box');
  const summaryArText = document.getElementById('summary-ar-text');
  const btnCopyOriginal = document.getElementById('btn-copy-original');

  // Section 3
  const tabBtnFast = document.getElementById('tab-btn-fast');
  const tabBtnDirect = document.getElementById('tab-btn-direct');
  const tabBtnNative = document.getElementById('tab-btn-native');
  const fastWordsBar = document.getElementById('fast-words-bar');
  const wordInspector = document.getElementById('word-inspector');
  const inspWordDe = document.getElementById('insp-word-de');
  const inspWordAr = document.getElementById('insp-word-ar');
  const btnInspSpeak = document.getElementById('btn-insp-speak');
  const btnInspSaveClip = document.getElementById('btn-insp-save-clip');
  const btnInspCopy = document.getElementById('btn-insp-copy');
  const inspUsageSlot = document.getElementById('insp-usage-slot');
  const inspPrepSlot = document.getElementById('insp-prep-slot');
  const correctedHeroBox = document.getElementById('corrected-hero-box');
  const sentenceArabicMeaning = document.getElementById('sentence-arabic-meaning');
  const btnSpeakCorrected = document.getElementById('btn-speak-corrected');
  const btnCopyGerman = document.getElementById('btn-copy-german');
  const btnCopyArabic = document.getElementById('btn-copy-arabic');
  const btnClipCorrected = document.getElementById('btn-clip-corrected');
  const btnTtsToggleRate = document.getElementById('btn-tts-toggle-rate');
  const turnsList = document.getElementById('turns-list');
  const btnRefreshTurns = document.getElementById('btn-refresh-turns');
  const selectionPopup = document.getElementById('selection-popup');
  const selMeaningBox = document.getElementById('sel-meaning-box');
  const selWordDe = document.getElementById('sel-word-de');
  const selWordAr = document.getElementById('sel-word-ar');
  const selCtxBadge = document.getElementById('sel-ctx-badge');
  const selOtherMeanings = document.getElementById('sel-other-meanings');
  const selBtnCopy = document.getElementById('sel-btn-copy');
  const selBtnClip = document.getElementById('sel-btn-clip');
  const selBtnSpecial = document.getElementById('sel-btn-special');
  const selBtnSpeak = document.getElementById('sel-btn-speak');
  const selBtnAsk = document.getElementById('sel-btn-ask');

  // Assistant in Section 3
  const assistantQuestionInput = document.getElementById('assistant-question-input');
  const btnAssistantSend = document.getElementById('btn-assistant-send');
  const assistantChatList = document.getElementById('assistant-chat-list');

  // Section 4
  const replacementsContainer = document.getElementById('replacements-container');
  const sec4FilterChips = document.querySelectorAll('.sec4-filter-bar .btn-filter-chip');

  // Section 5
  const radarRulesContainer = document.getElementById('radar-rules-container');
  const radarStatsBars = document.getElementById('radar-stats-bars');
  const btnRefreshRadar = document.getElementById('btn-refresh-radar');

  // Section 6
  const clipsListContainer = document.getElementById('clips-list-container');
  const clipsFilterAllBtn = document.getElementById('clips-filter-all-btn');
  const clipsFilterSpecialBtn = document.getElementById('clips-filter-special-btn');
  const clipsFilterAllCount = document.getElementById('clips-filter-all-count');
  const clipsFilterSpecialCount = document.getElementById('clips-filter-special-count');
  const btnAddClipManual = document.getElementById('btn-add-clip-manual');
  const btnPasteExplainClip = document.getElementById('btn-paste-explain-clip');
  const btnExportClipsDocx = document.getElementById('btn-export-clips-docx');
  const btnExportClipsJson = document.getElementById('btn-export-clips-json');
  const btnImportClipsJson = document.getElementById('btn-import-clips-json');
  const importJsonFileInput = document.getElementById('import-json-file-input');
  const btnClearAllClips = document.getElementById('btn-clear-all-clips');

  // Top Nav Actions & Click-Only Tools Drawer
  const btnExportWord = document.getElementById('btn-export-word');
  const btnClearTurns = document.getElementById('btn-clear-turns');
  const btnTelegramBackup = document.getElementById('btn-telegram-backup');
  const btnOpenHelp = document.getElementById('btn-open-help');
  const btnCloseHelp = document.getElementById('btn-close-help');
  const helpModal = document.getElementById('help-modal');
  const toggleCoachMenuBtn = document.getElementById('toggle-coach-menu-btn');
  const coachToolsDrawer = document.getElementById('coach-tools-drawer');
  const silenceDelaySelect = document.getElementById('silence-delay-select');

  function setCoachMenuOpen(open) {
    if (!coachToolsDrawer || !toggleCoachMenuBtn) return;
    const shouldOpen = Boolean(open);
    coachToolsDrawer.classList.toggle('open', shouldOpen);
    toggleCoachMenuBtn.setAttribute('aria-expanded', shouldOpen ? 'true' : 'false');
  }

  function setSection2Expanded(expanded) {
    state.sec2Expanded = Boolean(expanded);
    if (sec2Section) {
      sec2Section.classList.toggle('is-collapsed', !state.sec2Expanded);
    }
    if (sec2ToggleHeader) {
      sec2ToggleHeader.setAttribute('aria-expanded', state.sec2Expanded ? 'true' : 'false');
    }
    if (sec2CollapsibleBody) {
      sec2CollapsibleBody.setAttribute('aria-hidden', state.sec2Expanded ? 'false' : 'true');
    }
    if (sec2CollapseChevron) {
      sec2CollapseChevron.setAttribute('aria-label', state.sec2Expanded ? 'طي تحليل الأخطاء' : 'عرض تحليل الأخطاء');
    }
  }

  // Toast
  const toastBox = document.getElementById('toast-box');
  const toastMessage = document.getElementById('toast-message');
  const toastUndoBtn = document.getElementById('toast-undo-btn');

  // ============================================================================
  // Helpers: Toast Notification & HTML Escape
  // ============================================================================
  let toastTimer = null;
  function showToast(message, duration = 3500, onAction = null, actionLabel = 'تراجع ↺') {
    if (!toastBox) return;
    clearTimeout(toastTimer);
    toastMessage.textContent = message;

    if (onAction) {
      toastUndoBtn.textContent = actionLabel || 'تراجع ↺';
      toastUndoBtn.style.display = 'inline-block';
      toastUndoBtn.onclick = () => {
        toastBox.classList.remove('show');
        onAction();
      };
    } else {
      toastUndoBtn.style.display = 'none';
      toastUndoBtn.onclick = null;
    }

    toastBox.classList.add('show');
    toastTimer = setTimeout(() => {
      toastBox.classList.remove('show');
    }, duration);
  }

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function copyToClipboard(text, successMsg = 'تم النسخ للحافظة 📋') {
    if (!text) return;
    navigator.clipboard.writeText(text).then(
      () => showToast(successMsg, 2000),
      () => showToast('تعذر النسخ التلقائي.', 2000)
    );
  }

  // ============================================================================
  // Server Health & Status
  // ============================================================================
  function updateLatencyBadge(text) {
    if (!latencyIndicator) return;
    if (!text) {
      latencyIndicator.textContent = '';
      latencyIndicator.style.display = 'none';
    } else {
      latencyIndicator.textContent = text;
      latencyIndicator.style.display = 'inline-block';
    }
  }

  async function checkServerHealth() {
    try {
      await fetch('/api/health');
    } catch {}
  }

  function enforceBrowserMicLock() {
    state.micEngine = 'browser';
    try { localStorage.removeItem('coach_mic_engine'); } catch (_) {}
  }

  // ============================================================================
  // Browser Speech Synthesis (TTS) & Coordinated Audio
  // ============================================================================
  function getGermanVoice() {
    if (!('speechSynthesis' in window)) return null;
    const voices = window.speechSynthesis.getVoices();
    return (
      voices.find((v) => v.lang === 'de-DE' || v.lang === 'de_DE') ||
      voices.find((v) => v.lang.startsWith('de')) ||
      null
    );
  }

  function stopSpeaking() {
    if ('speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (err) {
        console.warn('speechSynthesis cancel error:', err);
      }
    }
    state.isTtsSpeaking = false;
    if (btnSpeakCorrected) {
      btnSpeakCorrected.innerHTML = '<span>🔊</span><span>استمع للقطعة</span>';
    }
  }

  let _coachTtsAudio = null;
  let _coachTtsSeq = 0;

  function _fallbackCoachSpeechSynth(text, seq, onDone) {
    if (!('speechSynthesis' in window) || !text) {
      state.isTtsSpeaking = false;
      if (onDone) onDone();
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = 'de-DE';
      utterance.rate = state.speechRate;
      const voice = getGermanVoice();
      if (voice) utterance.voice = voice;

      state.isTtsSpeaking = true;
      const finishTts = () => {
        if (seq !== _coachTtsSeq) return;
        state.isTtsSpeaking = false;
        if (onDone) onDone();
      };
      utterance.onend = finishTts;
      utterance.onerror = finishTts;
      window.speechSynthesis.speak(utterance);
    } catch (e) {
      state.isTtsSpeaking = false;
      console.warn('SpeechSynthesis error:', e);
      if (onDone) onDone();
    }
  }

  function speakGerman(text, onDone = null) {
    const cleanText = String(text || '').trim();
    if (!cleanText) {
      if (onDone) onDone();
      return;
    }

    // Automatically turn off the microphone when audio plays
    if (state.isRecording) {
      stopRecording(true);
      showToast('🔇 تم إيقاف المايك تلقائياً للاستماع للصوت', 2000);
    }

    const seq = ++_coachTtsSeq;
    if (_coachTtsAudio) {
      try { _coachTtsAudio.pause(); _coachTtsAudio.src = ''; } catch (_) {}
      _coachTtsAudio = null;
    }
    if ('speechSynthesis' in window) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
    }

    if (typeof Audio !== 'undefined') {
      try {
        const audio = new Audio(`/api/tts?text=${encodeURIComponent(cleanText)}&lang=de`);
        audio.playbackRate = state.speechRate || 0.95;
        _coachTtsAudio = audio;
        state.isTtsSpeaking = true;
        let fellBack = false;
        const triggerFallback = () => {
          if (fellBack || seq !== _coachTtsSeq) return;
          fellBack = true;
          if (_coachTtsAudio === audio) _coachTtsAudio = null;
          _fallbackCoachSpeechSynth(cleanText, seq, onDone);
        };
        audio.onended = () => {
          if (_coachTtsAudio === audio) _coachTtsAudio = null;
          if (seq !== _coachTtsSeq) return;
          state.isTtsSpeaking = false;
          if (onDone) onDone();
        };
        audio.onerror = triggerFallback;
        const playPromise = audio.play();
        if (playPromise && typeof playPromise.catch === 'function') {
          playPromise.catch(() => triggerFallback());
        }
        return;
      } catch (_) {}
    }

    _fallbackCoachSpeechSynth(cleanText, seq, onDone);
  }

  if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => getGermanVoice();
  }

  // ============================================================================
  // Browser Web Speech API Engine (Permanently Locked, 10s Auto-Stop)
  // ============================================================================
  function updateLiveStatus(_text) {
    // Intentionally silent in decluttered Section 1 UI; transient notifications use auto-fading showToast().
  }

  async function startAudioLevelMonitor() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.audioStream = stream;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      state.audioContext = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      source.connect(analyser);
      state.audioAnalyser = analyser;

      if (micVolumeMeter) micVolumeMeter.style.display = 'inline-block';

      const dataArray = new Uint8Array(analyser.frequencyBinCount);
      function checkVolume() {
        if (!state.isRecording) {
          stopAudioLevelMonitor();
          return;
        }
        analyser.getByteFrequencyData(dataArray);
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
        const avg = sum / dataArray.length;
        const percent = Math.min(100, Math.round((avg / 128) * 100));
        if (micVolumeBar) {
          micVolumeBar.style.width = `${percent}%`;
          micVolumeBar.style.background = percent > 12 ? '#10B981' : '#F59E0B';
        }
        state.audioAnimFrame = requestAnimationFrame(checkVolume);
      }
      checkVolume();
    } catch (err) {
      console.warn('Audio level monitor error (non-fatal):', err);
    }
  }

  function stopAudioLevelMonitor() {
    if (state.audioAnimFrame) {
      cancelAnimationFrame(state.audioAnimFrame);
      state.audioAnimFrame = null;
    }
    if (state.audioStream) {
      state.audioStream.getTracks().forEach((t) => t.stop());
      state.audioStream = null;
    }
    if (state.audioContext && state.audioContext.state !== 'closed') {
      state.audioContext.close().catch(() => {});
      state.audioContext = null;
    }
    if (micVolumeMeter) micVolumeMeter.style.display = 'none';
    if (micVolumeBar) micVolumeBar.style.width = '0%';
  }

  // 10-Second Inactivity Auto-Stop Timer (flushes any unsubmitted speech cleanly)
  const MIC_IDLE_AUTOSTOP_MS = 10000;
  const DIRECT_TRANS_FINAL_COALESCE_MS = 150;
  const DIRECT_TRANS_PAUSE_DEBOUNCE_MS = 500;

  function normalizeDirectMode(mode) {
    if (mode === 'de_to_ar' || mode === 'de-ar') return 'de-ar';
    if (mode === 'ar_to_de' || mode === 'ar-de') return 'ar-de';
    return 'correct';
  }

  function isDirectTranslationMode() {
    return state.inputMode === 'de-ar' || state.inputMode === 'ar-de';
  }

  function buildDirectTranslationKey(mode, rawText) {
    const normMode = normalizeDirectMode(mode);
    const normalizedText = String(rawText || '').replace(/\s+/g, ' ').trim().toLowerCase();
    return `${normMode}::${normalizedText}`;
  }

  function clearDirectTranslationTimers() {
    clearTimeout(state.directTransTimer);
    state.directTransTimer = null;
  }

  function normalizeVoiceCommandText(raw) {
    return String(raw || '')
      .replace(/[\u0660-\u0669]/g, (d) => String(d.charCodeAt(0) - 0x0660))
      .replace(/[\u06F0-\u06F9]/g, (d) => String(d.charCodeAt(0) - 0x06F0))
      .replace(/[\u064B-\u065F\u0670]/g, '')
      .replace(/[أإآٱ]/g, 'ا')
      .replace(/ى/g, 'ي')
      .replace(/ة/g, 'ه')
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function matchesResetVoiceCommand(rawText) {
    const norm = normalizeVoiceCommandText(rawText);
    if (!norm) return false;
    return /(?:^|\s)(?:1\s*2\s*3|eins\s+zwei\s+drei|واحد\s+(?:اثنين|اتنين)\s+(?:ثلاثه|ثلاث|تلاته))$/.test(norm);
  }

  const LANG_SWITCH_DE_TO_AR_STANDALONE = new Set([
    'arabisch',
    'wechsel',
    'wechseln',
    'arabi',
    'arabie',
    'araby',
    'araber',
    'arab',
    'arabiya',
    'عربي',
  ]);

  const LANG_SWITCH_AR_TO_DE_STANDALONE = new Set([
    'الماني',
    'المانيه',
    'دويتش',
    'جيرمن',
    'deutsch',
  ]);

  // Tail-safe patterns work even immediately after a long sentence
  const TAIL_DE_TO_AR_RE = /(?:^|\s)(?:[2٢\u06F2][\s,،.-]*[2٢\u06F2][\s,،.-]*[2٢\u06F2]|zwei\s+zwei\s+zwei|(?:auf|zu|wechsel(?:\s+zu)?|bitte)\s+arabisch)[.!?,،؟\s]*$/iu;
  const TAIL_AR_TO_DE_RE = /(?:^|\s)(?:[3٣\u06F3][\s,،.-]*[3٣\u06F3][\s,،.-]*[3٣\u06F3]|(?:تلات[ةه]|ثلاث[ةه])\s+(?:تلات[ةه]|ثلاث[ةه])\s+(?:تلات[ةه]|ثلاث[ةه])|(?:حول|افتح|مايك)\s+[أإآٱا]?لمان[يى]|بال[أإآٱا]?لمان[يى])[.!?,،؟\s]*$/iu;

  function playVoiceCue(type = 'reset') {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      if (!state.voiceCueAudioCtx || state.voiceCueAudioCtx.state === 'closed') {
        state.voiceCueAudioCtx = new AudioCtx();
      }
      const ctx = state.voiceCueAudioCtx;
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        try { ctx.resume(); } catch {}
      }
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const now = ctx.currentTime || 0;
      // Soft distinct pitches: 'de' higher than 'ar'; 'reset' warm gentle chime
      const freq = type === 'de' ? 840 : (type === 'ar' ? 620 : 540);
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      if (type === 'reset') {
        osc.frequency.setValueAtTime(660, now + 0.04);
      }
      gain.gain.setValueAtTime(0.06, now);
      if (typeof gain.gain.exponentialRampToValueAtTime === 'function') {
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.085);
      }
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.085);
    } catch (_) {}
  }

  function updateMicHeardPreview(langCode, rawSnippet = '') {
    if (!micHeardPill) return;
    if (!state.isRecording) {
      micHeardPill.style.display = 'none';
      micHeardPill.textContent = '';
      return;
    }
    const prefix = langCode === 'ar-EG' ? '🎙️ AR' : '🎙️ DE';
    const clean = String(rawSnippet || '').replace(/\s+/g, ' ').trim();
    micHeardPill.textContent = clean ? `${prefix} · سمع: "${clean.slice(0, 48)}"` : `${prefix} · يستمع...`;
    micHeardPill.style.display = 'inline-flex';
  }

  function matchLanguageSwitchCommand(latestSegmentRaw, deltaText, combinedBeforeCheck, isFreshTurn, activeMicLang) {
    // 1) Tail-safe command matching anywhere (standalone or trailing after a sentence)
    const tailPool = [latestSegmentRaw, deltaText, combinedBeforeCheck].filter(Boolean);
    for (const candidate of tailPool) {
      const noTashkeel = String(candidate).replace(/[\u064B-\u065F\u0670]/g, '');
      if (activeMicLang === 'de-DE' && TAIL_DE_TO_AR_RE.test(noTashkeel)) {
        return { targetLang: 'ar-EG', tailRegex: TAIL_DE_TO_AR_RE };
      }
      if (activeMicLang === 'ar-EG' && TAIL_AR_TO_DE_RE.test(noTashkeel)) {
        return { targetLang: 'de-DE', tailRegex: TAIL_AR_TO_DE_RE };
      }
    }

    // 2) Short standalone / fresh segment matching (<= 3 words)
    const standalonePool = isFreshTurn
      ? [latestSegmentRaw, deltaText]
      : [combinedBeforeCheck];

    for (const candidate of standalonePool) {
      const norm = normalizeVoiceCommandText(candidate);
      if (!norm) continue;
      const words = norm.split(' ').filter(Boolean);
      if (words.length < 1 || words.length > 3) continue;
      const joined = words.join(' ');
      if (activeMicLang === 'de-DE' && LANG_SWITCH_DE_TO_AR_STANDALONE.has(joined)) {
        return { targetLang: 'ar-EG', tailRegex: null };
      }
      if (activeMicLang === 'ar-EG' && LANG_SWITCH_AR_TO_DE_STANDALONE.has(joined)) {
        return { targetLang: 'de-DE', tailRegex: null };
      }
    }
    return null;
  }

  function detectDominantTextScript(rawText) {
    const s = String(rawText || '');
    const arMatches = s.match(/[\u0600-\u06FF]/g) || [];
    const deMatches = s.match(/[A-Za-zÄÖÜäöüß]/g) || [];
    if (arMatches.length === 0 && deMatches.length === 0) return null;
    if (arMatches.length > deMatches.length && (arMatches.length >= 2 || deMatches.length === 0)) return 'ar';
    if (deMatches.length > arMatches.length && (deMatches.length >= 2 || arMatches.length === 0)) return 'de';
    return null;
  }

  function resetConversationWorkspace(options = {}) {
    if (mainInput) mainInput.value = '';
    state.accumulatedSpeech = '';
    state.lastSubmittedText = '';
    state.lastProcessedLength = 0;
    state.turnSubmittedForCurrentBuffer = false;
    state.sessionPassages = [];
    state.fastResult = null;
    state.fullLoadedKey = '';
    clearTimeout(state.typingTimer);
    clearTimeout(state.silenceTimer);
    clearDirectTranslationTimers();
    if (state.directTransAbortController) {
      try { state.directTransAbortController.abort(); } catch {}
      state.directTransAbortController = null;
      state.directTransInFlightKey = '';
    }
    state.lastTranslatedKey = '';
    if (state.currentAbortController) {
      try { state.currentAbortController.abort(); } catch {}
      state.currentAbortController = null;
    }
    if (state.detailsAbortController) {
      try { state.detailsAbortController.abort(); } catch {}
      state.detailsAbortController = null;
    }
    state.correctionRequestId++;

    renderSection2();
    setSection2Expanded(false);
    renderSection3();
    renderSection4();
    renderSection5();

    if (wordInspector) wordInspector.classList.remove('show');
    state.lastCorrection = null;

    state.sessionSentences = 0;
    state.sessionErrors = 0;
    state.sessionCorrect = 0;
    state.lastDirectTranslation = null;
    if (directTransMeta) directTransMeta.textContent = '';
    if (directTransResult) directTransResult.textContent = '';
    updateLatencyBadge('');
    applyInputModeUI();

    if (options.toastMessage) {
      showToast(options.toastMessage, options.toastDuration || 1800);
    }
  }

  function triggerCleanVoiceReset(activeLangOverride = null) {
    const activeLang = activeLangOverride || state.activeMicLang || 'de-DE';
    resetConversationWorkspace({ toastMessage: '🧹 تم تصفير المحادثة', toastDuration: 1800 });
    playVoiceCue('reset');
    if (state.isRecording) {
      resetMicSilenceTimer();
      startRecordingSession(activeLang, { delayMs: 180 });
    }
  }

  function switchActiveMicLanguage(targetLang, options = {}) {
    if (!targetLang || (targetLang !== 'de-DE' && targetLang !== 'ar-EG')) return;
    clearTimeout(state.silenceTimer);
    clearDirectTranslationTimers();
    clearTimeout(state.micRestartTimer);
    clearTimeout(state.micSessionDelayTimer);
    state.activeMicLang = targetLang;
    state.isRecording = true;

    if (targetLang === 'ar-EG') {
      if (state.inputMode === 'de-ar') {
        if (mainInput) mainInput.value = '';
        state.accumulatedSpeech = '';
        state.turnSubmittedForCurrentBuffer = false;
        setInputMode('ar-de', { autoTranslateExisting: false });
      } else if (typeof options.cleanedPrefix === 'string') {
        if (mainInput) mainInput.value = options.cleanedPrefix;
        state.accumulatedSpeech = options.cleanedPrefix;
      }
      if (btnMicAr) btnMicAr.classList.add('active-recording');
      if (btnMicDe) btnMicDe.classList.remove('active-recording');
      state.pendingVoiceCue = { type: 'ar', toast: '🇪🇬 المايك العربي جاهز' };
    } else {
      if (state.inputMode === 'ar-de') {
        if (mainInput) mainInput.value = '';
        state.accumulatedSpeech = '';
        state.turnSubmittedForCurrentBuffer = false;
        setInputMode('de-ar', { autoTranslateExisting: false });
      } else if (typeof options.cleanedPrefix === 'string') {
        if (mainInput) mainInput.value = options.cleanedPrefix;
        state.accumulatedSpeech = options.cleanedPrefix;
      }
      if (btnMicDe) btnMicDe.classList.add('active-recording');
      if (btnMicAr) btnMicAr.classList.remove('active-recording');
      state.pendingVoiceCue = { type: 'de', toast: '🇩🇪 المايك الألماني جاهز' };
    }

    updateMicHeardPreview(targetLang, '');
    resetMicSilenceTimer();
    startRecordingSession(targetLang, { delayMs: 180 });
  }

  function flushPendingDirectTranslationIfAny() {
    if (!isDirectTranslationMode()) return false;
    const pendingText = mainInput ? mainInput.value.trim() : '';
    if (pendingText.length < 2) return false;
    const key = buildDirectTranslationKey(state.inputMode, pendingText);
    if (key === state.lastTranslatedKey || key === state.directTransInFlightKey) return false;
    clearDirectTranslationTimers();
    clearTimeout(state.typingTimer);
    clearTimeout(state.silenceTimer);
    submitDirectTranslation(true);
    return true;
  }

  function flushPendingTranscriptAndAutoStopMic() {
    if (!state.isRecording) return;
    if (isDirectTranslationMode()) {
      flushPendingDirectTranslationIfAny();
    } else {
      const pendingText = mainInput ? mainInput.value.trim() : '';
      if (state.autoCorrectEnabled && pendingText.length >= 2 && pendingText !== state.lastSubmittedText) {
        clearTimeout(state.silenceTimer);
        handleActiveInputSubmit(true, true);
      }
    }
    stopRecording(true);
    showToast('🎙️ تم إيقاف المايك تلقائياً بعد 10 ثوانٍ من الصمت', 2500);
  }

  function resetMicSilenceTimer() {
    clearTimeout(state.micSilenceAutoStopTimer);
    if (!state.isRecording) return;

    state.lastSpeechTimestamp = Date.now();
    state.micSilenceAutoStopTimer = setTimeout(() => {
      flushPendingTranscriptAndAutoStopMic();
    }, MIC_IDLE_AUTOSTOP_MS);
  }

  function clearMicSilenceTimer() {
    clearTimeout(state.micSilenceAutoStopTimer);
    state.micSilenceAutoStopTimer = null;
  }

  // Create a clean, isolated SpeechRecognition session guarded by micSessionId
  function createSpeechRecognition(langCode, sessionToken) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const isSecure = window.isSecureContext || location.hostname === 'localhost' || location.hostname === '127.0.0.1';

    if (!SpeechRecognition || !isSecure) {
      if (micNotice) micNotice.style.display = 'flex';
      if (!isSecure) {
        if (confirm('🎙️ لتشغيل المايك الصوتي المباشر، يشترط المتصفح الاتصال المشفر (HTTPS).\n\nهل ترغب بالانتقال فوراً للرابط الآمن المشفر لتفعيل المايك؟')) {
          if (window.top && window.top !== window) {
            window.top.location.href = 'https://deutsch.srv2162066.hstgr.cloud/';
          } else {
            window.location.href = 'https://deutsch.srv2162066.hstgr.cloud/coach/';
          }
        }
      } else {
        showToast('⚠️ المتصفح لا يدعم التعرف الصوتي المباشر. يرجى استخدام Google Chrome أو Edge.', 4000);
      }
      return null;
    }

    try {
      const rec = new SpeechRecognition();
      rec.continuous = true;
      rec.interimResults = true;
      rec.maxAlternatives = 1;
      rec.lang = langCode;

      rec.onstart = () => {
        if (sessionToken !== state.micSessionId) return;
        state.isRecording = true;
        state.activeMicLang = langCode;
        resetMicSilenceTimer();
        if (btnMicStop) btnMicStop.classList.add('recording-active');
        if (langCode === 'de-DE') {
          btnMicDe.classList.add('active-recording');
          btnMicAr.classList.remove('active-recording');
        } else {
          btnMicAr.classList.add('active-recording');
          btnMicDe.classList.remove('active-recording');
        }
        updateMicHeardPreview(langCode, '');
        if (state.pendingVoiceCue && state.pendingVoiceCue.type === (langCode === 'ar-EG' ? 'ar' : 'de')) {
          const cue = state.pendingVoiceCue;
          state.pendingVoiceCue = null;
          playVoiceCue(cue.type);
          showToast(cue.toast, 2000);
        }
        updateLiveStatus('🎙️ المايك متصل ويستمع الآن...');
      };

      rec.onaudiostart = () => {
        if (sessionToken !== state.micSessionId) return;
        resetMicSilenceTimer();
        updateLiveStatus('🎙️ تم فتح قناة الصوت في المايك...');
      };

      rec.onsoundstart = () => {
        if (sessionToken !== state.micSessionId) return;
        if (state.isTtsSpeaking) return;
        resetMicSilenceTimer();
      };

      rec.onspeechstart = () => {
        if (sessionToken !== state.micSessionId) return;
        resetMicSilenceTimer();
        clearTimeout(state.silenceTimer); // User resumed speaking: cancel pending auto-correction
        clearDirectTranslationTimers();
        updateLiveStatus('🗣️ تم التقاط صوت كلام...');
      };

      rec.onresult = (event) => {
        if (sessionToken !== state.micSessionId) return;
        if (state.isTtsSpeaking) return;
        resetMicSilenceTimer();

        const resultsLen = event.results ? event.results.length : 0;
        const startIdx = Math.max(event.resultIndex || 0, state.speechResultOffset || 0);
        let finalChunk = '';
        let interimChunk = '';

        for (let i = startIdx; i < resultsLen; i++) {
          const item = event.results[i];
          const text = String(item[0].transcript || '');
          if (item.isFinal) {
            finalChunk += (finalChunk && text && !/\s$/.test(finalChunk) && !/^\s/.test(text) ? ' ' : '') + text;
          } else {
            interimChunk += (interimChunk && text && !/\s$/.test(interimChunk) && !/^\s/.test(text) ? ' ' : '') + text;
          }
        }

        if (!finalChunk.trim() && !interimChunk.trim()) {
          return;
        }

        const latestSegmentRaw = resultsLen > startIdx
          ? String((event.results[resultsLen - 1] && event.results[resultsLen - 1][0] && event.results[resultsLen - 1][0].transcript) || '').trim()
          : '';
        const latestDelta = (finalChunk + ' ' + interimChunk).trim();
        const combinedBeforeCheck = ((state.accumulatedSpeech ? state.accumulatedSpeech + ' ' : '') + latestDelta).trim();

        updateMicHeardPreview(state.activeMicLang || langCode, latestSegmentRaw || latestDelta);

        const nowMs = Date.now();
        const canFireVoiceCmd = (nowMs - (state.lastVoiceCmdTimestamp || 0)) >= 900;

        // Voice Command 1: Instant Clean Conversation Reset ("1 2 3" / "eins zwei drei" / "واحد اتنين تلاتة")
        if (
          canFireVoiceCmd
          && (matchesResetVoiceCommand(latestSegmentRaw) || matchesResetVoiceCommand(latestDelta) || matchesResetVoiceCommand(combinedBeforeCheck))
        ) {
          state.lastVoiceCmdTimestamp = nowMs;
          state.speechResultOffset = resultsLen;
          triggerCleanVoiceReset(state.activeMicLang || langCode || 'de-DE');
          return;
        }

        // Voice Command 2: Tail-safe + standalone short-utterance Mic Language Switch (de-DE <-> ar-EG)
        const isFreshTurn = !state.accumulatedSpeech || state.turnSubmittedForCurrentBuffer;
        const switchMatch = canFireVoiceCmd
          ? matchLanguageSwitchCommand(latestSegmentRaw, latestDelta, combinedBeforeCheck, isFreshTurn, state.activeMicLang || langCode)
          : null;
        if (switchMatch) {
          state.lastVoiceCmdTimestamp = nowMs;
          state.speechResultOffset = resultsLen;
          const cleanedPrefix = switchMatch.tailRegex
            ? combinedBeforeCheck.replace(/[\u064B-\u065F\u0670]/g, '').replace(switchMatch.tailRegex, '').trim()
            : null;
          switchActiveMicLanguage(switchMatch.targetLang, { cleanedPrefix });
          return;
        }

        const hasFinalChunk = Boolean(finalChunk.trim());

        // Accumulate finalized speech segments
        if (hasFinalChunk) {
          state.accumulatedSpeech = (state.accumulatedSpeech ? state.accumulatedSpeech + ' ' : '') + finalChunk.trim();
        }
        state.turnSubmittedForCurrentBuffer = false;

        const currentDisplay = (state.accumulatedSpeech ? state.accumulatedSpeech + ' ' : '') + interimChunk;
        mainInput.value = currentDisplay.trim();

        if (interimChunk) {
          updateLiveStatus(`🎙️ جاري الاستماع: ${interimChunk.slice(0, 30)}...`);
        } else {
          updateLiveStatus('⚡ جاهز للتصحيح التلقائي');
        }

        // Zero-Gemini Hands-Free Instant Auto-Translation in direct translation modes
        if (isDirectTranslationMode()) {
          clearDirectTranslationTimers();
          clearTimeout(state.silenceTimer);
          const textToSubmit = mainInput.value.trim();
          if (textToSubmit.length >= 2) {
            const candidateKey = buildDirectTranslationKey(state.inputMode, textToSubmit);
            if (candidateKey !== state.lastTranslatedKey && candidateKey !== state.directTransInFlightKey) {
              const delayMs = hasFinalChunk ? DIRECT_TRANS_FINAL_COALESCE_MS : DIRECT_TRANS_PAUSE_DEBOUNCE_MS;
              state.directTransTimer = setTimeout(() => {
                if (!state.isTtsSpeaking && isDirectTranslationMode()) {
                  submitDirectTranslation(true);
                }
              }, delayMs);
            }
          }
          return;
        }

        if (!state.autoCorrectEnabled && state.inputMode === 'correct') return;

        // Reset silence timer on any speech event (cancels premature mid-sentence submissions)
        clearTimeout(state.silenceTimer);

        // Debounce: Wait for configured silence delay before sending
        const textToSubmit = mainInput.value.trim();
        if (textToSubmit.length >= 3 && textToSubmit !== state.lastSubmittedText) {
          const delayMs = state.silenceDelayMs || 1200;
          state.silenceTimer = setTimeout(() => {
            if (!state.isTtsSpeaking) {
              handleActiveInputSubmit(true, true);
            }
          }, delayMs);
        }
      };

      rec.onerror = (e) => {
        if (sessionToken !== state.micSessionId) return;
        console.warn('Speech recognition error:', e.error);
        if (e.error === 'not-allowed') {
          showToast('❌ تم حظر الميكروفون! اضغط على علامة القفل بجوار الرابط في المتصفح واسمح بالمايك.', 4500);
          stopRecording();
        } else if (e.error === 'network') {
          showToast('⚠️ انقطع اتصال خدمة التعرف الصوتي (Google Speech Network). جاري إعادة الربط...', 3500);
        } else if (e.error === 'audio-capture') {
          showToast('❌ لم يتم العثور على ميكروفون، أو المايك مشغول في تطبيق آخر.', 4000);
          stopRecording();
        } else if (e.error === 'no-speech') {
          // Normal pause in natural speech
        }
      };

      rec.onend = () => {
        if (sessionToken !== state.micSessionId) return;

        // Immediately translate any trailing spoken text in direct translation modes
        flushPendingDirectTranslationIfAny();

        // Stop if 10 seconds of silence elapsed
        if (state.lastSpeechTimestamp > 0 && Date.now() - state.lastSpeechTimestamp >= MIC_IDLE_AUTOSTOP_MS) {
          flushPendingTranscriptAndAutoStopMic();
          return;
        }

        // Continuous listening auto-restart with a clean fresh instance
        if (state.isRecording && state.continuousMicEnabled && !state.isTtsSpeaking) {
          clearTimeout(state.micRestartTimer);
          state.micRestartTimer = setTimeout(() => {
            if (sessionToken === state.micSessionId && state.isRecording && !state.isTtsSpeaking) {
              startRecordingSession(state.activeMicLang, { delayMs: 0 });
            }
          }, 200);
        } else if (!state.isRecording) {
          stopRecordingUI();
          stopAudioLevelMonitor();
        }
      };

      return rec;
    } catch (err) {
      console.warn('Failed to instantiate SpeechRecognition:', err);
      return null;
    }
  }

  function startRecordingSession(langCode, options = {}) {
    if (!langCode) return;
    clearTimeout(state.micRestartTimer);
    clearTimeout(state.micSessionDelayTimer);
    state.speechResultOffset = 0;

    const sessionToken = ++state.micSessionId;
    const oldRec = state.recognition;
    state.recognition = null;
    if (oldRec) {
      try {
        oldRec.onstart = null;
        oldRec.onend = null;
        oldRec.onerror = null;
        oldRec.onresult = null;
        oldRec.onaudiostart = null;
        oldRec.onsoundstart = null;
        oldRec.onspeechstart = null;
        oldRec.abort();
      } catch {}
    }

    const launchFresh = () => {
      if (sessionToken !== state.micSessionId || !state.isRecording) return;
      const rec = createSpeechRecognition(langCode, sessionToken);
      if (!rec) return;
      state.recognition = rec;
      try {
        rec.start();
      } catch (e) {
        console.warn('Recognition start error:', e);
        setTimeout(() => {
          if (sessionToken === state.micSessionId && state.isRecording && state.recognition === rec) {
            try { rec.start(); } catch {}
          }
        }, 250);
      }
    };

    const delayMs = options.delayMs !== undefined ? options.delayMs : (oldRec ? 180 : 0);
    if (delayMs > 0) {
      state.micSessionDelayTimer = setTimeout(launchFresh, delayMs);
    } else {
      launchFresh();
    }
  }

  function startRecording(langCode) {
    stopSpeaking(); // Immediately stop any voice reading when starting recording

    // Clicking the active mic toggles it off
    if (state.isRecording && state.activeMicLang === langCode) {
      stopRecording();
      return;
    }

    // Switching languages while already recording
    const hadActiveRec = Boolean(state.recognition);
    if (state.isRecording && state.activeMicLang !== langCode) {
      stopRecording(true);
    }

    // Auto-align translation direction if the user taps 🇩🇪/🇪🇬 mic while inside a direct translation tab
    if (state.inputMode === 'ar-de' && langCode === 'de-DE') {
      setInputMode('de-ar', { autoTranslateExisting: false });
    } else if (state.inputMode === 'de-ar' && langCode === 'ar-EG') {
      setInputMode('ar-de', { autoTranslateExisting: false });
    }

    // Locked permanently to Browser Web Speech API
    enforceBrowserMicLock();
    state.accumulatedSpeech = mainInput.value.trim();
    state.lastProcessedLength = state.accumulatedSpeech.length;
    state.activeMicLang = langCode;
    state.isRecording = true;

    resetMicSilenceTimer();
    startRecordingSession(langCode, { delayMs: hadActiveRec ? 180 : 0 });
    startAudioLevelMonitor();
  }

  function stopRecording(keepSpeaking = false) {
    flushPendingDirectTranslationIfAny();
    state.isRecording = false;
    state.activeMicLang = null;
    state.micSessionId++;
    clearMicSilenceTimer();
    clearTimeout(state.silenceTimer);
    clearDirectTranslationTimers();
    clearTimeout(state.micRestartTimer);
    clearTimeout(state.micSessionDelayTimer);
    state.micSessionDelayTimer = null;
    if (!keepSpeaking) {
      stopSpeaking();
    }

    stopRecordingUI();
    stopAudioLevelMonitor();

    if (state.recognition) {
      try {
        state.recognition.onstart = null;
        state.recognition.onend = null;
        state.recognition.onerror = null;
        state.recognition.onresult = null;
        state.recognition.stop();
      } catch {}
      state.recognition = null;
    }
  }

  function stopRecordingUI() {
    if (btnMicDe) btnMicDe.classList.remove('active-recording');
    if (btnMicAr) btnMicAr.classList.remove('active-recording');
    if (btnMicStop) btnMicStop.classList.remove('recording-active');
    if (micVolumeMeter) micVolumeMeter.style.display = 'none';
    if (micHeardPill) {
      micHeardPill.style.display = 'none';
      micHeardPill.textContent = '';
    }
  }

  // No-op UI compatibility helper after Section 1 stats strip removal
  function updateSessionStatsUI() {}

  // Helpers to get full passage text across sentences
  function getFullOriginalText() {
    if (state.sessionPassages.length === 0) return mainInput.value.trim();
    return state.sessionPassages.map((p) => p.original).join(' ');
  }

  function getSentenceKey(text, level, tone) {
    return `${(level || 'B2').toUpperCase()}:${(tone || 'du').toLowerCase()}:${String(text || '').trim()}`;
  }

  function applySec3TabsUI() {
    if (tabBtnFast) tabBtnFast.classList.toggle('active', state.activeSec3Tab === 'fast');
    if (tabBtnDirect) tabBtnDirect.classList.toggle('active', state.activeSec3Tab === 'direct');
    if (tabBtnNative) tabBtnNative.classList.toggle('active', state.activeSec3Tab === 'native');
  }

  function getFullCorrectedGerman() {
    if (state.activeSec3Tab === 'fast' && state.fastResult && state.fastResult.correct) {
      return state.fastResult.correct;
    }
    const isNative = state.activeSec3Tab === 'native';
    if (state.sessionPassages.length === 0) {
      if (state.lastCorrection) {
        return isNative
          ? (state.lastCorrection.native_version || state.lastCorrection.corrected_text || '')
          : (state.lastCorrection.direct_correction || state.lastCorrection.corrected_text || '');
      }
      return (state.fastResult && state.fastResult.correct) || '';
    }
    return state.sessionPassages
      .map((p) => (isNative ? (p.native || p.corrected) : (p.direct || p.corrected)))
      .join(' ');
  }

  function getFullArabicTranslation() {
    if (state.activeSec3Tab === 'fast' && state.fastResult && state.fastResult.ar) {
      return state.fastResult.ar;
    }
    const isNative = state.activeSec3Tab === 'native';
    if (state.sessionPassages.length === 0) {
      if (state.lastCorrection) {
        return isNative
          ? (state.lastCorrection.native_arabic_meaning || state.lastCorrection.arabic_meaning || '')
          : (state.lastCorrection.direct_arabic_meaning || state.lastCorrection.arabic_meaning || '');
      }
      return (state.fastResult && state.fastResult.ar) || '';
    }
    return state.sessionPassages
      .map((p) => (isNative ? (p.nativeArabic || p.arabic) : (p.directArabic || p.arabic)))
      .filter(Boolean)
      .join(' ');
  }

  function renderFastWordsBar(words) {
    if (!fastWordsBar) return;
    if (state.activeSec3Tab !== 'fast' || !Array.isArray(words) || words.length === 0) {
      fastWordsBar.style.display = 'none';
      fastWordsBar.innerHTML = '';
      return;
    }
    fastWordsBar.innerHTML = `<span class="fast-words-label">🔑 كلمات سريعة:</span>` + words.map((w) => `
      <button type="button" class="fast-word-chip" data-fast-word="${escapeHtml(w.word)}" title="اضغط لسماع النطق وفحص الكلمة">
        <span class="fast-word-de" dir="ltr">${escapeHtml(w.word)}</span>
        <span style="color:#94A3B8;">=</span>
        <span class="fast-word-ar">${escapeHtml(w.ar)}</span>
      </button>
    `).join('');
    fastWordsBar.style.display = 'flex';
    fastWordsBar.querySelectorAll('.fast-word-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        const w = btn.getAttribute('data-fast-word') || '';
        if (w) inspectWord(w);
      });
    });
  }

  function showCleanRetryToast(rawMsg, status, retryFn) {
    const isRate = status === 429 || /429|RESOURCE_EXHAUSTED/i.test(rawMsg);
    const isBusy = (
      isRate ||
      status === 502 ||
      status === 503 ||
      status === 504 ||
      /503|504|UNAVAILABLE|AI Correction Service Error|Gemini API|All candidate|All fast-stream|\{.*\}/i.test(rawMsg)
    );
    let cleanMsg = rawMsg;
    if (isRate) {
      cleanMsg = '⏳ وصلنا للحد المجاني المؤقت للطلبات. انتظر بضع ثوانٍ ثم اضغط إعادة المحاولة.';
    } else if (isBusy || !cleanMsg) {
      cleanMsg = '⏳ يوجد ضغط مؤقت على خوادم الذكاء الاصطناعي حالياً. اضغط إعادة المحاولة.';
    }
    showToast(cleanMsg, 9000, retryFn, '🔄 إعادة المحاولة');
    updateLiveStatus('⏳ ضغط مؤقت على الخادم — اضغط إعادة المحاولة');
  }

  // ============================================================================
  // Section 1 & 2 & 3: Sentence Correction (Fast Stream Tab vs Full On-Demand)
  // ============================================================================
  async function submitFastStreamCorrection(textToSubmit, requestId, isFromSpeech, forceRefresh = false) {
    state.fastResult = {
      key: getSentenceKey(textToSubmit, state.level, state.tone),
      original: textToSubmit,
      correct: '',
      ar: '',
      words: [],
      isStreaming: true,
      ttftMs: null,
      elapsedMs: null,
      cached: false,
    };
    renderSection3();
    renderFastWordsBar([]);

    const response = await fetch('/api/correct/fast-stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: textToSubmit,
        level: state.level,
        tone: state.tone,
        force_refresh: Boolean(forceRefresh),
      }),
      signal: state.currentAbortController ? state.currentAbortController.signal : undefined,
    });

    if (requestId !== state.correctionRequestId) return;
    if (!response.ok || !response.body) {
      const errJson = await response.json().catch(() => ({}));
      const err = new Error(errJson.detail || 'تعذر التصحيح السريع حالياً.');
      err.status = response.status;
      throw err;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let gotDone = false;

    const applyFastEvent = (ev) => {
      if (requestId !== state.correctionRequestId || !ev) return;
      if (ev.type === 'error') {
        const err = new Error(ev.detail || 'تعذر التصحيح السريع حالياً.');
        err.status = ev.status || 503;
        throw err;
      }
      if (ev.type === 'chunk') {
        if (ev.ttft_ms && !state.fastResult.ttftMs) {
          state.fastResult.ttftMs = ev.ttft_ms;
          updateLatencyBadge(`⚡ ${Math.round(ev.ttft_ms)} ms...`);
        }
        state.fastResult.correct = ev.correct || '';
        state.fastResult.ar = ev.ar || '';
        state.fastResult.words = Array.isArray(ev.words) ? ev.words : [];
        state.fastResult.isStreaming = true;
        renderSection3();
      } else if (ev.type === 'done') {
        gotDone = true;
        state.fastResult.correct = ev.correct || state.fastResult.correct || textToSubmit;
        state.fastResult.ar = ev.ar || state.fastResult.ar || '';
        state.fastResult.words = Array.isArray(ev.words) ? ev.words : (state.fastResult.words || []);
        state.fastResult.isStreaming = false;
        state.fastResult.ttftMs = ev.ttft_ms || state.fastResult.ttftMs || ev.elapsed_ms || 0;
        state.fastResult.elapsedMs = ev.elapsed_ms || 0;
        state.fastResult.cached = Boolean(ev.cached);

        if (ev.cached) {
          updateLatencyBadge(`${ev.elapsed_ms || 0} ms`);
        } else {
          const ttftLabel = Math.round(state.fastResult.ttftMs || 0);
          const totalSec = ((ev.elapsed_ms || 0) / 1000).toFixed(2);
          updateLatencyBadge(`⚡ ${ttftLabel}ms / ${totalSec}s`);
        }
        setSection2Expanded(false);
        renderSection3();
        if (state.fastResult.correct && state.autoTtsEnabled) {
          speakGerman(state.fastResult.correct);
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const jsonPart = trimmed.slice(5).trim();
        if (!jsonPart) continue;
        let ev = null;
        try { ev = JSON.parse(jsonPart); } catch (_) { continue; }
        applyFastEvent(ev);
      }
    }
    if (buffer.trim().startsWith('data:')) {
      try {
        applyFastEvent(JSON.parse(buffer.trim().slice(5).trim()));
      } catch (_) {}
    }
    if (!gotDone && requestId === state.correctionRequestId && state.fastResult) {
      state.fastResult.isStreaming = false;
      renderSection3();
    }
  }

  async function submitFullCorrection(textToSubmit, requestId, isFromSpeech) {
    const reqKey = getSentenceKey(textToSubmit, state.level, state.tone);
    const response = await fetch('/api/correct', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: textToSubmit,
        level: state.level,
        tone: state.tone,
      }),
      signal: state.currentAbortController ? state.currentAbortController.signal : undefined,
    });

    if (requestId !== state.correctionRequestId) return;

    if (!response.ok) {
      const errJson = await response.json().catch(() => ({}));
      const apiErr = new Error(errJson.detail || 'حدث خطأ أثناء معالجة الجملة.');
      apiErr.status = response.status;
      throw apiErr;
    }

    const result = await response.json();
    if (requestId !== state.correctionRequestId) return;

    state.lastCorrection = result;
    state.fullLoadedKey = reqKey;

    updateLatencyBadge(`${result.elapsed_ms || 0} ms`);

    const original = result.original_text || textToSubmit;
    const errors = result.errors || result.replacements || [];
    const replacements = result.replacements || result.errors || [];
    const taggedErrors = errors.map((err, eIdx) => ({ ...err, errId: `err-0-${eIdx}` }));

    let originalHtml = escapeHtml(original);
    if (!result.is_correct && taggedErrors.length > 0) {
      const spansToMark = [];
      taggedErrors.forEach((err) => {
        const wrong = (err.original || err.wrong || '').trim();
        if (!wrong) return;
        const cat = err.category || 'grammar';
        const strikeClass = cat === 'logic_l1' ? 'strike-logic' : (cat === 'style' ? 'strike-style' : 'strike-grammar');

        let pos = 0;
        while (pos < original.length) {
          const idx = original.toLowerCase().indexOf(wrong.toLowerCase(), pos);
          if (idx === -1) break;
          spansToMark.push({
            start: idx,
            end: idx + wrong.length,
            wrongText: original.slice(idx, idx + wrong.length),
            strikeClass,
            errId: err.errId,
            cat,
          });
          pos = idx + wrong.length;
        }
      });

      spansToMark.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
      const filteredSpans = [];
      let lastEnd = 0;
      spansToMark.forEach((s) => {
        if (s.start >= lastEnd) {
          filteredSpans.push(s);
          lastEnd = s.end;
        }
      });

      if (filteredSpans.length > 0) {
        let cursor = 0;
        let builtHtml = '';
        filteredSpans.forEach((s) => {
          if (s.start > cursor) builtHtml += escapeHtml(original.slice(cursor, s.start));
          const catTitle = s.cat === 'logic_l1' ? 'منطق وفخ عربي' : (s.cat === 'style' ? 'أسلوب وتكرار' : 'قواعد ونحو');
          builtHtml += `<span class="strike-wrong ${s.strikeClass}" title="${catTitle}">${escapeHtml(s.wrongText)}</span>`;
          cursor = s.end;
        });
        if (cursor < original.length) builtHtml += escapeHtml(original.slice(cursor));
        originalHtml = builtHtml;
      }
    }

    const needsStage2Details = (
      !result.is_correct &&
      !result.details_loaded &&
      !(Array.isArray(result.radar_rules) && result.radar_rules.length > 0)
    );

    state.sessionPassages = [{
      original,
      originalHtml,
      direct: result.direct_correction || result.corrected_text || original,
      native: result.native_version || result.corrected_text || original,
      corrected: result.direct_correction || result.corrected_text || original,
      directArabic: result.direct_arabic_meaning || result.arabic_meaning || '',
      nativeArabic: result.native_arabic_meaning || result.arabic_meaning || '',
      arabic: result.direct_arabic_meaning || result.arabic_meaning || '',
      errors: taggedErrors,
      replacements,
      radarRules: result.radar_rules || [],
      contextualExamples: result.contextual_examples || [],
      detailsLoading: needsStage2Details,
      summaryAr: result.summary_ar || '',
      isCorrect: !!result.is_correct,
    }];

    state.sessionSentences = 1;
    const realErrCount = taggedErrors.length;
    if (result.is_correct || realErrCount === 0) {
      state.sessionCorrect = 1;
      state.sessionErrors = 0;
    } else {
      state.sessionErrors = realErrCount;
      state.sessionCorrect = 0;
    }
    updateSessionStatsUI();

    renderSection2();
    setSection2Expanded(false);
    renderSection3();
    renderSection4();
    renderSection5();

    const textToSpeak = state.activeSec3Tab === 'native'
      ? (result.native_version || result.corrected_text)
      : (result.direct_correction || result.corrected_text);

    if (textToSpeak && state.autoTtsEnabled) {
      speakGerman(textToSpeak);
    }

    updateLiveStatus(result.cached ? '⚡ تم التصحيح الفوري (كاش)' : '✅ تم التصحيح والتحليل بنجاح');
    showToast(result.cached ? '⚡ استجابة فورية من كاش SQLite' : '✅ تم التصحيح بنجاح', 1800);

    if (needsStage2Details) {
      fetchCorrectionDetailsAsync(requestId, result);
    }
  }

  function bindClickableGermanWords(containerEl) {
    if (!containerEl) return;
    containerEl.querySelectorAll('.clickable-word').forEach((el) => {
      el.addEventListener('click', () => {
        const word = el.getAttribute('data-word');
        inspectWord(word);
        if (typeof showPopupForElement === 'function') {
          showPopupForElement(el, word);
        }
      });
    });
  }

  const DIRECT_TRANS_LS_KEY = 'coach_direct_trans_v1';

  function getDirectTransLocalCache(cacheKey) {
    try {
      const store = JSON.parse(localStorage.getItem(DIRECT_TRANS_LS_KEY) || '{}');
      return store && typeof store[cacheKey] === 'string' ? store[cacheKey] : '';
    } catch {
      return '';
    }
  }

  function saveDirectTransLocalCache(cacheKey, translatedText) {
    if (!cacheKey || !translatedText) return;
    try {
      const store = JSON.parse(localStorage.getItem(DIRECT_TRANS_LS_KEY) || '{}') || {};
      const keys = Object.keys(store);
      if (keys.length >= 200) {
        delete store[keys[0]];
      }
      store[cacheKey] = translatedText;
      localStorage.setItem(DIRECT_TRANS_LS_KEY, JSON.stringify(store));
    } catch {}
  }

  function applyInputModeUI() {
    const m = ['correct', 'de-ar', 'ar-de'].includes(state.inputMode) ? state.inputMode : 'correct';
    state.inputMode = m;
    if (modeTabCorrect) modeTabCorrect.classList.toggle('active', m === 'correct');
    if (modeTabDeAr) modeTabDeAr.classList.toggle('active', m === 'de-ar');
    if (modeTabArDe) modeTabArDe.classList.toggle('active', m === 'ar-de');

    if (mainInput) {
      if (m === 'ar-de') {
        mainInput.dir = 'rtl';
        mainInput.classList.remove('ltr-text');
        mainInput.placeholder = 'اكتب أو انطق بالعربي للترجمة للألمانية...';
      } else if (m === 'de-ar') {
        mainInput.dir = 'ltr';
        mainInput.classList.add('ltr-text');
        mainInput.placeholder = 'اكتب أو انطق بالألماني للترجمة للعربية...';
      } else {
        mainInput.dir = 'ltr';
        mainInput.classList.add('ltr-text');
        mainInput.placeholder = 'تحدث بالألماني أو اكتب جملتك هنا (يمكنك كتابة كلمات عربية في المنتصف إذا نسيت الكلمة الألمانية)...';
      }
    }

    if (btnSubmitCorrect) {
      const spanEl = btnSubmitCorrect.querySelector('span:last-child');
      if (spanEl) {
        spanEl.textContent = m === 'de-ar' ? '🌐 ترجم لعربي' : (m === 'ar-de' ? '🌐 ترجم لألماني' : '⚡ صحّح');
      }
    }

    if (directTranslateCard) {
      if (m === 'correct') {
        directTranslateCard.style.display = 'none';
      } else {
        directTranslateCard.style.display = 'block';
        if (!state.lastDirectTranslation && directTransResult) {
          directTransResult.textContent = m === 'ar-de'
            ? 'الترجمة الألمانية ستظهر هنا...'
            : 'الترجمة العربية ستظهر هنا...';
          directTransResult.dir = m === 'ar-de' ? 'ltr' : 'rtl';
        }
      }
    }
  }

  function renderDirectTranslationCard(payload) {
    if (!directTranslateCard || !directTransResult) return;
    directTranslateCard.style.display = 'block';
    const { translatedText, targetLang, elapsedMs, sourceProvider, cached } = payload;

    if (directTransMeta) {
      directTransMeta.textContent = cached ? '⚡ 0ms' : `${sourceProvider || 'mymemory'} · ${elapsedMs ?? 0}ms`;
    }

    if (!translatedText) {
      directTransResult.dir = 'rtl';
      directTransResult.innerHTML = '<span style="color:#B91C1C;">⚠️ تعذرت الترجمة الفورية مؤقتاً. حاول مرة أخرى.</span>';
      return;
    }

    if (targetLang === 'de') {
      directTransResult.dir = 'ltr';
      directTransResult.classList.add('de-text');
      directTransResult.innerHTML = renderTokenizedGermanWithGenders(translatedText, { clickable: true });
      bindClickableGermanWords(directTransResult);
    } else {
      directTransResult.dir = 'rtl';
      directTransResult.classList.remove('de-text');
      directTransResult.textContent = translatedText;
    }
  }

  async function submitDirectTranslation(isAuto = false) {
    if (!isDirectTranslationMode()) return;

    const cleanText = mainInput ? mainInput.value.trim() : '';
    if (!cleanText) {
      state.lastTranslatedKey = '';
      if (state.directTransAbortController) {
        try { state.directTransAbortController.abort(); } catch {}
        state.directTransAbortController = null;
        state.directTransInFlightKey = '';
      }
      if (!isAuto) showToast('يرجى كتابة أو نطق نص للترجمة أولاً.', 2000);
      return;
    }

    // Automatic script detection for typed/pasted text inside direct translation modes (Zero AI)
    const detectedScript = detectDominantTextScript(cleanText);
    if (detectedScript === 'ar' && state.inputMode === 'de-ar') {
      state.inputMode = 'ar-de';
      try { localStorage.setItem('coach_input_mode', 'ar-de'); } catch (_) {}
      applyInputModeUI();
    } else if (detectedScript === 'de' && state.inputMode === 'ar-de') {
      state.inputMode = 'de-ar';
      try { localStorage.setItem('coach_input_mode', 'de-ar'); } catch (_) {}
      applyInputModeUI();
    }

    const requestKey = buildDirectTranslationKey(state.inputMode, cleanText);
    if (requestKey === state.lastTranslatedKey && state.lastDirectTranslation && state.lastDirectTranslation.translatedText) {
      state.turnSubmittedForCurrentBuffer = true;
      return;
    }
    if (requestKey === state.directTransInFlightKey) {
      return;
    }

    const sourceLang = state.inputMode === 'ar-de' ? 'ar' : 'de';
    const targetLang = sourceLang === 'ar' ? 'de' : 'ar';
    const localKey = `${sourceLang}|${targetLang}|${cleanText.replace(/\s+/g, ' ').trim().toLowerCase()}`;
    state.lastSubmittedText = cleanText;
    state.turnSubmittedForCurrentBuffer = true;

    // Layer 1: Browser localStorage instant cache
    const localHit = getDirectTransLocalCache(localKey);
    if (localHit) {
      if (state.directTransAbortController) {
        try { state.directTransAbortController.abort(); } catch {}
        state.directTransAbortController = null;
        state.directTransInFlightKey = '';
      }
      state.lastTranslatedKey = requestKey;
      state.lastDirectTranslation = {
        sourceText: cleanText,
        translatedText: localHit,
        sourceLang,
        targetLang,
        elapsedMs: 0,
        sourceProvider: 'localStorage',
        cached: true,
      };
      renderDirectTranslationCard(state.lastDirectTranslation);
      updateLatencyBadge('0 ms');
      return;
    }

    if (state.directTransAbortController) {
      try { state.directTransAbortController.abort(); } catch {}
    }
    const ctrl = new AbortController();
    state.directTransAbortController = ctrl;
    state.directTransInFlightKey = requestKey;

    if (!isAuto && btnSubmitCorrect) btnSubmitCorrect.disabled = true;
    if (spinnerCorrect) spinnerCorrect.style.display = 'inline-block';
    updateLiveStatus('🌐 جاري الترجمة الفورية (بدون Gemini)...');

    try {
      const res = await fetch('/api/translate/direct', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: cleanText, source: sourceLang, target: targetLang }),
        signal: ctrl.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (ctrl.signal.aborted || !isDirectTranslationMode()) return;

      const translated = String(data.translated_text || data.arabic_meaning || '').trim();
      if (translated) {
        saveDirectTransLocalCache(localKey, translated);
        state.lastTranslatedKey = requestKey;
      }
      state.lastDirectTranslation = {
        sourceText: cleanText,
        translatedText: translated,
        sourceLang,
        targetLang,
        elapsedMs: data.elapsed_ms ?? 0,
        sourceProvider: data.source || 'mymemory',
        cached: !!data.cached,
      };
      renderDirectTranslationCard(state.lastDirectTranslation);
      updateLatencyBadge(`${data.elapsed_ms ?? 0} ms`);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      console.warn('Direct translation error:', err);
      showToast('⚠️ تعذرت الترجمة الفورية حالياً.', 2200);
    } finally {
      if (state.directTransAbortController === ctrl) {
        if (btnSubmitCorrect) btnSubmitCorrect.disabled = false;
        if (spinnerCorrect) spinnerCorrect.style.display = 'none';
        state.directTransAbortController = null;
        state.directTransInFlightKey = '';
      }
    }
  }

  function setInputMode(nextMode, options = {}) {
    const normalized = normalizeDirectMode(nextMode);
    const prevMode = state.inputMode;
    state.inputMode = normalized;
    state.lastSubmittedText = '';
    state.lastTranslatedKey = '';
    clearDirectTranslationTimers();
    clearTimeout(state.typingTimer);
    clearTimeout(state.silenceTimer);
    if (state.directTransAbortController && prevMode !== normalized) {
      try { state.directTransAbortController.abort(); } catch {}
      state.directTransAbortController = null;
      state.directTransInFlightKey = '';
    }
    if (prevMode !== normalized) {
      state.lastDirectTranslation = null;
    }
    try { localStorage.setItem('coach_input_mode', normalized); } catch (_) {}
    applyInputModeUI();
    const cur = mainInput ? mainInput.value.trim() : '';
    if (options.autoTranslateExisting !== false && normalized !== 'correct' && cur.length >= 2) {
      submitDirectTranslation(true);
    }
  }

  function handleActiveInputSubmit(isAuto = false, isFromSpeech = false) {
    if (isDirectTranslationMode()) {
      clearTimeout(state.typingTimer);
      clearTimeout(state.silenceTimer);
      clearDirectTranslationTimers();
      return submitDirectTranslation(isAuto);
    }
    return submitCorrection(isAuto, isFromSpeech);
  }

  async function submitCorrection(isAuto = false, isFromSpeech = false, forceMode = null) {
    if (!forceMode && isDirectTranslationMode()) {
      clearDirectTranslationTimers();
      return submitDirectTranslation(isAuto);
    }
    const fullText = mainInput.value.trim();
    if (!fullText) {
      if (!isAuto) showToast('يرجى كتابة أو نطق جملة أولاً.', 2000);
      return;
    }

    let textToSubmit = fullText;
    if (!isFromSpeech && !forceMode) {
      const selStart = mainInput.selectionStart;
      const selEnd = mainInput.selectionEnd;
      if (selStart !== undefined && selEnd !== undefined && selEnd > selStart) {
        const selected = mainInput.value.substring(selStart, selEnd).trim();
        if (selected.length >= 2) textToSubmit = selected;
      }
    }

    if (isAuto && !forceMode && textToSubmit === state.lastSubmittedText) {
      return;
    }

    if (state.currentAbortController) {
      try { state.currentAbortController.abort(); } catch {}
    }
    if (state.detailsAbortController) {
      try { state.detailsAbortController.abort(); } catch {}
    }
    state.currentAbortController = new AbortController();
    const requestId = ++state.correctionRequestId;
    state.lastSubmittedText = textToSubmit;
    state.turnSubmittedForCurrentBuffer = true;

    const targetMode = forceMode || state.activeSec3Tab || 'fast';
    const isFastMode = targetMode === 'fast';

    btnSubmitCorrect.disabled = true;
    spinnerCorrect.style.display = 'inline-block';
    updateLiveStatus(isFastMode ? '⚡ جاري البث السريع للتصحيح...' : '⏳ جاري التحليل الشامل والتصحيح...');

    try {
      if (isFastMode) {
        await submitFastStreamCorrection(textToSubmit, requestId, isFromSpeech);
      } else {
        await submitFullCorrection(textToSubmit, requestId, isFromSpeech);
      }
    } catch (err) {
      if (err.name === 'AbortError' || requestId !== state.correctionRequestId) return;
      if (isFastMode && state.fastResult) {
        state.fastResult.isStreaming = false;
        renderSection3();
      }
      showCleanRetryToast(String((err && err.message) || ''), err && err.status, () => {
        state.lastSubmittedText = '';
        submitCorrection(false, isFromSpeech, targetMode);
      });
    } finally {
      if (requestId === state.correctionRequestId) {
        btnSubmitCorrect.disabled = false;
        spinnerCorrect.style.display = 'none';
        state.currentAbortController = null;
      }
    }
  }

  // Stage 2 Non-Blocking Details Fetch (/api/correct/details)
  async function fetchCorrectionDetailsAsync(requestId, stage1Result) {
    if (!stage1Result || stage1Result.is_correct) return;
    const ctrl = new AbortController();
    state.detailsAbortController = ctrl;
    try {
      const res = await fetch('/api/correct/details', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          original_text: stage1Result.original_text || '',
          direct_correction: stage1Result.direct_correction || stage1Result.corrected_text || '',
          level: stage1Result.level || state.level,
          tone: stage1Result.tone || state.tone,
          correction_id: stage1Result.id || null,
        }),
        signal: ctrl.signal,
      });
      if (!res.ok || requestId !== state.correctionRequestId) return;
      const details = await res.json();
      if (requestId !== state.correctionRequestId) return;

      if (state.lastCorrection) {
        state.lastCorrection.radar_rules = details.radar_rules || [];
        state.lastCorrection.contextual_examples = details.contextual_examples || [];
        state.lastCorrection.details_loaded = true;
      }
      if (state.sessionPassages[0]) {
        state.sessionPassages[0].radarRules = details.radar_rules || [];
        state.sessionPassages[0].contextualExamples = details.contextual_examples || [];
        state.sessionPassages[0].detailsLoading = false;
      }
      renderSection5();
    } catch (err) {
      if (err.name === 'AbortError') return;
      if (requestId === state.correctionRequestId && state.sessionPassages[0]) {
        state.sessionPassages[0].detailsLoading = false;
        renderSection5();
      }
    } finally {
      if (state.detailsAbortController === ctrl) {
        state.detailsAbortController = null;
      }
    }
  }

  // Auto-save turn directly to SQLite
  async function autoSaveTurnDirect(result) {
    if (!result) return;
    try {
      const userSentence = result.original_text || mainInput.value.trim();
      const corrected = result.corrected_text || userSentence;
      if (!userSentence && !corrected) return;

      const res = await fetch('/api/turns', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_sentence: userSentence,
          corrected_german: corrected,
          arabic_meaning: result.arabic_meaning || '',
          is_correct: !!result.is_correct,
          summary_ar: result.summary_ar || '',
        }),
      });
      if (res.ok) {
        loadTurns();
      }
    } catch (e) {
      console.warn('Auto save turn error:', e);
    }
  }

  // Render Section 2: Text Before Correction (Unified Passage - قطعة متصلة)
  function renderSection2() {
    if (!originalDiffBox) return;

    const totalErrors = state.sessionPassages.reduce(
      (sum, p) => sum + ((p && Array.isArray(p.errors) ? p.errors.length : 0)),
      0
    );
    if (sec2ErrorCountBadge) {
      if (state.sessionPassages.length > 0 && totalErrors > 0) {
        const label = totalErrors === 1 ? 'خطأ واحد' : (totalErrors <= 10 ? `${totalErrors} أخطاء` : `${totalErrors} خطأ`);
        sec2ErrorCountBadge.textContent = label;
        sec2ErrorCountBadge.style.display = 'inline-flex';
      } else {
        sec2ErrorCountBadge.textContent = '';
        sec2ErrorCountBadge.style.display = 'none';
      }
    }

    if (state.sessionPassages.length === 0) {
      originalDiffBox.innerHTML = '<span style="color: #9CA3AF;">النص الأصلي مع التظليل المشطوب على مواضع الخلل النحوي والسياقي سيظهر هنا كقطعة متصلة...</span>';
      if (summaryArBox) summaryArBox.style.display = 'none';
      return;
    }

    // Join all original sentences into one continuous paragraph (قطعة)
    const passageHtml = state.sessionPassages
      .map((p) => p.originalHtml)
      .join(' ');

    originalDiffBox.innerHTML = passageHtml;

    // Collect summaries
    const summaries = state.sessionPassages
      .map((p) => p.summaryAr)
      .filter(Boolean);

    if (summaries.length > 0 && summaryArBox && summaryArText) {
      summaryArBox.style.display = 'flex';
      const unique = [...new Set(summaries)];
      summaryArText.textContent = unique.join(' | ');
    } else if (summaryArBox) {
      summaryArBox.style.display = 'none';
    }
  }

  // ============================================================================
  // 3-Color German Noun Gender Highlighter Engine (der=Blue, das=Green, die=Pink)
  // ============================================================================
  const NOUN_GENDER_MAP = {
    // Neuter (das -> Crisp Green)
    badezimmer: 'das', zimmer: 'das', wohnzimmer: 'das', schlafzimmer: 'das', klassenzimmer: 'das',
    haus: 'das', krankenhaus: 'das', rathaus: 'das', kaufhaus: 'das', buch: 'das', kind: 'das',
    auto: 'das', wasser: 'das', brot: 'das', geld: 'das', jahr: 'das', leben: 'das', essen: 'das',
    problem: 'das', thema: 'das', projekt: 'das', ziel: 'das', beispiel: 'das', fenster: 'das',
    bett: 'das', bild: 'das', land: 'das', wort: 'das', gefühl: 'das', gespräch: 'das',
    ergebnis: 'das', angebot: 'das', geschäft: 'das', büro: 'das', handy: 'das', wetter: 'das',
    gerät: 'das', gebäude: 'das', gesetz: 'das', gewicht: 'das', gepäck: 'das', ereignis: 'das',
    erlebnis: 'das', gedächtnis: 'das', verständnis: 'das', verhältnis: 'das', dokument: 'das',
    medikament: 'das', instrument: 'das', apartment: 'das', zentrum: 'das', museum: 'das',
    studium: 'das', datum: 'das', praktikum: 'das', mädchen: 'das', brötchen: 'das',
    märchen: 'das', zeichen: 'das', treffen: 'das', schwimmen: 'das', rauchen: 'das',
    studieren: 'das', wochenende: 'das', hotel: 'das', café: 'das', restaurant: 'das',
    kino: 'das', theater: 'das', konzert: 'das', fahrrad: 'das', flugzeug: 'das',
    schiff: 'das', telefon: 'das', internet: 'das', licht: 'das', feuer: 'das', papier: 'das',
    // Masculine (der -> Blue)
    mann: 'der', baum: 'der', schatten: 'der', tisch: 'der', stuhl: 'der', tag: 'der',
    monat: 'der', weg: 'der', beruf: 'der', platz: 'der', bahnhof: 'der', zug: 'der',
    koffer: 'der', name: 'der', fehler: 'der', grund: 'der', erfolg: 'der', stress: 'der',
    laptop: 'der', computer: 'der', kaffee: 'der', tee: 'der', apfel: 'der', hund: 'der',
    freund: 'der', bruder: 'der', vater: 'der', sohn: 'der', arzt: 'der', lehrer: 'der',
    chef: 'der', kollege: 'der', nachbar: 'der', garten: 'der', park: 'der', markt: 'der',
    supermarkt: 'der', laden: 'der', schlüssel: 'der', spiegel: 'der', schrank: 'der',
    bodensee: 'der', film: 'der', sport: 'der', urlaub: 'der', termin: 'der', vertrag: 'der',
    antrag: 'der', beitrag: 'der', vorschlag: 'der', anfang: 'der', schluss: 'der', moment: 'der',
    augenblick: 'der', kopf: 'der', körper: 'der', rücken: 'der', fuß: 'der', arm: 'der',
    hunger: 'der', durst: 'der', regen: 'der', schnee: 'der', wind: 'der', himmel: 'der',
    // Feminine (die -> Pink/Rose-Red)
    frau: 'die', zeit: 'die', arbeit: 'die', stadt: 'die', straße: 'die', schule: 'die',
    sprache: 'die', frage: 'die', antwort: 'die', aufgabe: 'die', stunde: 'die', woche: 'die',
    nacht: 'die', tür: 'die', küche: 'die', musik: 'die', natur: 'die', welt: 'die',
    familie: 'die', idee: 'die', stelle: 'die', hilfe: 'die', regel: 'die', pause: 'die',
    reise: 'die', karte: 'die', wohnung: 'die', zeitung: 'die', übung: 'die', prüfung: 'die',
    erfahrung: 'die', meinung: 'die', lösung: 'die', bedeutung: 'die', entscheidung: 'die',
    umgebung: 'die', verantwortung: 'die', gesundheit: 'die', freiheit: 'die', wahrheit: 'die',
    sicherheit: 'die', gelegenheit: 'die', möglichkeit: 'die', fähigkeit: 'die', schwierigkeit: 'die',
    gesellschaft: 'die', wirtschaft: 'die', freundschaft: 'die', wissenschaft: 'die',
    information: 'die', situation: 'die', diskussion: 'die', organisation: 'die',
    universität: 'die', qualität: 'die', politik: 'die', technik: 'die', kritik: 'die',
    polizei: 'die', bäckerei: 'die', datei: 'die', reparatur: 'die', kultur: 'die',
    mutter: 'die', schwester: 'die', tochter: 'die', freundin: 'die', ärztin: 'die',
    lehrerin: 'die', kollegin: 'die', katze: 'die', blume: 'die', sonne: 'die', luft: 'die',
    hand: 'die', tasche: 'die', brille: 'die', uhr: 'die', milch: 'die', suppe: 'die',
    pizza: 'die', bananen: 'die', liebe: 'die', angst: 'die', lust: 'die', ruhe: 'die'
  };
  const dynamicGenderCache = {};
  const NON_NOUN_CAPITALS = new Set([
    'ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr', 'man', 'der', 'die', 'das', 'den', 'dem', 'des',
    'ein', 'eine', 'einen', 'einem', 'einer', 'eines', 'kein', 'keine', 'keinen', 'keinem', 'keiner',
    'mein', 'meine', 'dein', 'deine', 'sein', 'seine', 'ihr', 'ihre', 'unser', 'unsere', 'euer',
    'und', 'oder', 'aber', 'denn', 'sondern', 'weil', 'obwohl', 'dass', 'wenn', 'als', 'wie', 'wo',
    'wann', 'warum', 'was', 'wer', 'wen', 'wem', 'wessen', 'welcher', 'welche', 'welches',
    'in', 'im', 'an', 'am', 'auf', 'unter', 'über', 'vor', 'hinter', 'neben', 'zwischen', 'bei',
    'beim', 'mit', 'nach', 'seit', 'von', 'vom', 'zu', 'zum', 'zur', 'aus', 'für', 'gegen', 'ohne',
    'um', 'durch', 'ins', 'ans', 'aufs', 'heute', 'morgen', 'gestern', 'jetzt', 'hier', 'dort',
    'bitte', 'danke', 'hallo', 'guten', 'gute', 'gutes', 'guter', 'sehr', 'viele', 'viel', 'alle',
    'alles', 'immer', 'oft', 'manchmal', 'nie', 'schon', 'noch', 'nicht', 'ja', 'nein', 'vielleicht'
  ]);
  const DAT_GEN_FEM_PREPS = new Set(['in', 'an', 'auf', 'mit', 'zu', 'von', 'bei', 'aus', 'nach', 'seit', 'gegenüber', 'wegen', 'trotz', 'während', 'unter', 'über', 'vor', 'hinter', 'neben', 'zwischen']);

  function learnGenderFromGermanTerm(term) {
    const clean = (term || '').trim();
    const m = clean.match(/^(der|das|die)\s+([A-ZÄÖÜ][a-zäöüßA-ZÄÖÜ-]+)/);
    if (m) {
      dynamicGenderCache[m[2].toLowerCase()] = m[1].toLowerCase();
    }
  }

  function inferNounGenderByMorphology(lower) {
    if (/(chen|lein|ment|tum|um|zimmer|haus)$/.test(lower)) return 'das';
    if (/(ung|heit|keit|schaft|tion|sion|tät|ik|anz|enz|ei|ur|in)$/.test(lower) && lower.length > 4) return 'die';
    if (/(ismus|ling|ich|ig)$/.test(lower) && lower.length > 4) return 'der';
    return null;
  }

  function detectGermanNounGender(word, prevWord = '', prevPrevWord = '') {
    if (!word || !/^[A-ZÄÖÜ][a-zäöüßA-ZÄÖÜ-]+$/.test(word)) return null;
    const lower = word.toLowerCase();
    if (NON_NOUN_CAPITALS.has(lower)) return null;

    if (dynamicGenderCache[lower]) return dynamicGenderCache[lower];
    if (NOUN_GENDER_MAP[lower]) return NOUN_GENDER_MAP[lower];

    const morph = inferNounGenderByMorphology(lower);
    if (morph) return morph;

    const prev = (prevWord || '').toLowerCase();
    const prev2 = (prevPrevWord || '').toLowerCase();
    if (prev === 'das' || prev === 'ins' || prev === 'ans' || prev === 'aufs') return 'das';
    if (prev === 'zur' || prev === 'eine' || prev === 'keine' || prev === 'meine' || prev === 'deine' || prev === 'ihre' || prev === 'unsere') return 'die';
    if (prev === 'die') return 'die';
    if (prev === 'der') {
      if (DAT_GEN_FEM_PREPS.has(prev2)) return 'die';
      return 'der';
    }
    if (prev === 'den' || prev === 'einen' || prev === 'keinen' || prev === 'meinen' || prev === 'deinen') return 'der';
    return null;
  }

  function renderTokenizedGermanWithGenders(text, { clickable = false, spans = null } = {}) {
    const tokenRegex = /[\w\u00C0-\u017F]+|[^\w\s\u00C0-\u017F]+|\s+/g;
    const rawTokens = [];
    let match;
    while ((match = tokenRegex.exec(text)) !== null) {
      rawTokens.push({ token: match[0], start: match.index, end: match.index + match[0].length });
    }

    const wordIndices = [];
    rawTokens.forEach((t, idx) => {
      if (/^[\w\u00C0-\u017F]+$/.test(t.token)) {
        t.isWord = true;
        t.wordOrder = wordIndices.length;
        wordIndices.push(idx);
      } else {
        t.isWord = false;
      }
    });

    // Assign gender to nouns and explicit singular articles (der/das/die) immediately before a gendered noun
    for (let i = 0; i < wordIndices.length; i++) {
      const tokIdx = wordIndices[i];
      const word = rawTokens[tokIdx].token;
      const prevWord = i > 0 ? rawTokens[wordIndices[i - 1]].token : '';
      const prevPrevWord = i > 1 ? rawTokens[wordIndices[i - 2]].token : '';
      const gender = detectGermanNounGender(word, prevWord, prevPrevWord);
      if (gender) {
        rawTokens[tokIdx].gender = gender;
        const pLower = prevWord.toLowerCase();
        if (i > 0 && (pLower === 'der' || pLower === 'das' || pLower === 'die')) {
          if ((pLower === 'das' && gender === 'das') || (pLower === 'der' && (gender === 'der' || gender === 'die')) || (pLower === 'die' && gender === 'die')) {
            rawTokens[wordIndices[i - 1]].gender = gender;
          }
        }
      }
    }

    let html = '';
    for (const t of rawTokens) {
      const genderClass = t.gender ? `gender-${t.gender}` : '';
      const matchedSpan = spans ? spans.find((s) => s.start <= t.start && t.end <= s.end) : null;

      if (t.isWord) {
        if (clickable) {
          const classes = ['clickable-word'];
          if (genderClass) classes.push(genderClass);
          else if (matchedSpan) classes.push('diff-corrected-highlight');
          const titleAttr = matchedSpan && matchedSpan.tooltip ? ` title="${escapeHtml(matchedSpan.tooltip)}"` : '';
          html += `<span class="${classes.join(' ')}" data-word="${escapeHtml(t.token)}"${titleAttr}>${escapeHtml(t.token)}</span>`;
        } else if (genderClass) {
          html += `<span class="${genderClass}">${escapeHtml(t.token)}</span>`;
        } else {
          html += escapeHtml(t.token);
        }
      } else if (clickable && matchedSpan && !genderClass) {
        html += `<span class="diff-highlight-connector">${escapeHtml(t.token)}</span>`;
      } else {
        html += escapeHtml(t.token);
      }
    }
    return html;
  }

  // Render Section 3: Correct German Text (Fast Stream Default + Direct & Native)
  function renderSection3() {
    if (!correctedHeroBox) return;

    if (state.activeSec3Tab === 'fast') {
      const fast = state.fastResult;
      if (!fast || (!fast.correct && !fast.ar && !fast.isStreaming)) {
        correctedHeroBox.innerHTML = `
          <span style="color: #64748B;">القطعة الألمانية المصححة ستظهر هنا بالبث الفوري (كل كلمة قابلة للضغط للنطق والمعنى)...</span>
          <div id="sentence-arabic-meaning" class="sentence-translation-sub" style="display: none;"></div>
        `;
        renderFastWordsBar([]);
        return;
      }

      if (fast.isStreaming) {
        const liveGerman = fast.correct
          ? escapeHtml(fast.correct)
          : '<span style="color:#6EE7B7;">⚡ جاري التوليد...</span>';
        correctedHeroBox.innerHTML = `<span>${liveGerman}</span><span class="fast-stream-cursor" aria-hidden="true"></span>`;
      } else {
        correctedHeroBox.innerHTML = renderTokenizedGermanWithGenders(fast.correct, { clickable: true });
      }

      if (fast.ar) {
        const sub = document.createElement('div');
        sub.id = 'sentence-arabic-meaning';
        sub.className = 'sentence-translation-sub';
        sub.textContent = fast.ar;
        correctedHeroBox.appendChild(sub);
      }

      renderFastWordsBar(fast.words || []);

      if (!fast.isStreaming) {
        bindClickableGermanWords(correctedHeroBox);
      }
      return;
    }

    renderFastWordsBar([]);

    if (state.sessionPassages.length === 0) {
      correctedHeroBox.innerHTML = `
        <span style="color: #64748B;">القطعة الألمانية المصححة ستظهر هنا (كل كلمة قابلة للضغط للاستماع ومعرفة المعنى)...</span>
        <div id="sentence-arabic-meaning" class="sentence-translation-sub" style="display: none;"></div>
      `;
      return;
    }

    const isNativeTab = state.activeSec3Tab === 'native';
    let fullHtml = '';

    state.sessionPassages.forEach((p) => {
      const activeGermanText = isNativeTab ? (p.native || p.corrected || '') : (p.direct || p.corrected || '');
      const replacements = p.replacements || [];

      if (isNativeTab) {
        const passageHtml = renderTokenizedGermanWithGenders(activeGermanText, { clickable: true });
        if (fullHtml) fullHtml += ' ';
        fullHtml += passageHtml;
      } else {
        const spans = [];
        replacements.forEach((rep) => {
          const rawRight = (rep.right || rep.correction || '').trim();
          const rawWrong = (rep.wrong || rep.original || '').trim();
          const cleanRight = rawRight.replace(/^[^\w\u00C0-\u017F]+|[^\w\u00C0-\u017F]+$/g, '');
          const tooltip = rawWrong ? `تصحيح: "${rawRight}" بدلاً من "${rawWrong}"` : `تصحيح: "${rawRight}"`;

          let foundPhrase = false;
          if (cleanRight) {
            let pos = 0;
            while (pos < activeGermanText.length) {
              const idx = activeGermanText.toLowerCase().indexOf(cleanRight.toLowerCase(), pos);
              if (idx === -1) break;
              foundPhrase = true;
              spans.push({
                start: idx,
                end: idx + cleanRight.length,
                wrong: rawWrong,
                right: rawRight,
                why: rep.why || rep.explanation_ar || '',
                tooltip: tooltip,
              });
              pos = idx + cleanRight.length;
            }
          }

          if (!foundPhrase && cleanRight) {
            const rightWords = cleanRight.match(/[\w\u00C0-\u017F]+/g) || [];
            const wrongWords = new Set((rawWrong.match(/[\w\u00C0-\u017F]+/g) || []).map((w) => w.toLowerCase()));

            rightWords.forEach((w) => {
              if (!wrongWords.has(w.toLowerCase()) || rightWords.length === 1) {
                let pos = 0;
                while (pos < activeGermanText.length) {
                  const idx = activeGermanText.toLowerCase().indexOf(w.toLowerCase(), pos);
                  if (idx === -1) break;
                  const before = idx === 0 ? ' ' : activeGermanText[idx - 1];
                  const after = idx + w.length >= activeGermanText.length ? ' ' : activeGermanText[idx + w.length];
                  if (!/[\w\u00C0-\u017F]/.test(before) && !/[\w\u00C0-\u017F]/.test(after)) {
                    spans.push({
                      start: idx,
                      end: idx + w.length,
                      wrong: rawWrong,
                      right: rawRight,
                      why: rep.why || rep.explanation_ar || '',
                      tooltip: tooltip,
                    });
                  }
                  pos = idx + w.length;
                }
              }
            });
          }
        });

        const passageHtml = renderTokenizedGermanWithGenders(activeGermanText, { clickable: true, spans });
        if (fullHtml) fullHtml += ' ';
        fullHtml += passageHtml;
      }
    });

    correctedHeroBox.innerHTML = fullHtml;

    // Translation sub-block corresponding to active tab
    const fullArabic = getFullArabicTranslation();
    if (fullArabic) {
      const sub = document.createElement('div');
      sub.id = 'sentence-arabic-meaning';
      sub.className = 'sentence-translation-sub';
      sub.textContent = fullArabic;
      correctedHeroBox.appendChild(sub);
    }

    // Attach click events to clickable words
    correctedHeroBox.querySelectorAll('.clickable-word').forEach((el) => {
      el.addEventListener('click', () => {
        const word = el.getAttribute('data-word');
        inspectWord(word);
        if (typeof showPopupForElement === 'function') {
          showPopupForElement(el, word);
        }
      });
    });
  }

  // Clickable Word Inspector
  async function inspectWord(word) {
    if (!word) return;
    speakGerman(word);

    try {
      const res = await fetch('/api/word', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ word }),
      });
      if (res.ok) {
        const data = await res.json();
        state.currentWordData = data;
        learnGenderFromGermanTerm(data.german_word);
        inspWordDe.textContent = data.german_word || word;
        inspWordAr.textContent = data.arabic_meaning ? `— ${data.arabic_meaning}` : '';
        if (inspUsageSlot) {
          const starterHtml = renderStarterExampleHTML({ text: data.german_word || word, usage_meta: data.usage_meta });
          inspUsageSlot.innerHTML = starterHtml + renderUsageMetaHTML(data.usage_meta);
          inspUsageSlot.querySelectorAll('[data-speak-alt]').forEach((btn) => {
            btn.onclick = (e) => {
              e.stopPropagation();
              speakGerman(cleanSpokenStreetAlt(btn.getAttribute('data-speak-alt')));
            };
          });
        }
        if (inspPrepSlot) {
          inspPrepSlot.innerHTML = renderPrepositionMetaHTML(data.preposition_meta);
          inspPrepSlot.querySelectorAll('.prep-mini-ex-btn').forEach((btn) => {
            btn.onclick = (e) => {
              e.stopPropagation();
              speakGerman(btn.getAttribute('data-speak-prep-ex'));
            };
          });
        }
        wordInspector.classList.add('show');
      }
    } catch (e) {
      console.warn('Word inspect error:', e);
    }
  }

  // Render Section 4: Replaced Errors List (Cumulative across passage with Category Filtering)
  function renderSection4() {
    if (!replacementsContainer) return;
    replacementsContainer.innerHTML = '';

    const allReplacements = [];
    state.sessionPassages.forEach((p) => {
      if (p.replacements && p.replacements.length > 0) {
        allReplacements.push(...p.replacements);
      }
    });

    if (allReplacements.length === 0) {
      if (state.sessionPassages.length > 0) {
        replacementsContainer.innerHTML = `
          <div style="background:#FFFFFF; border:1px solid var(--sec4-border); border-radius:var(--radius-md); padding:12px; color:#059669; font-weight:700;">
            ✨ ممتاز! لم يتم رصد أي أخطاء في هذه القطعة حتى الآن.
          </div>`;
      }
      return;
    }

    // Apply Filter
    const filter = state.sec4Filter || 'all';
    const filtered = allReplacements.filter((rep) => {
      if (filter === 'all') return true;
      const cat = rep.category || 'grammar';
      if (filter === 'logic_l1') {
        return cat === 'logic_l1' || rep.arabic_trap === true;
      }
      return cat === filter;
    });

    if (filtered.length === 0) {
      replacementsContainer.innerHTML = `
        <div style="background:#FFFFFF; border:1px solid var(--sec4-border); border-radius:var(--radius-md); padding:12px; color:#6B7280; font-weight:600;">
          لا توجد عناصر مطابقة لهذا التصنيف في القطعة الحالية.
        </div>`;
      return;
    }

    filtered.forEach((rep) => {
      const card = document.createElement('div');
      card.className = 'replacement-card';

      const cat = rep.category || 'grammar';
      const catBadge = cat === 'logic_l1'
        ? '<span class="badge-cat-logic">🟠 منطق وفخ عربي</span>'
        : (cat === 'style' ? '<span class="badge-cat-style">🔵 أسلوب وتدفق</span>' : '<span class="badge-cat-grammar">🔴 قواعد ونحو</span>');

      const trapBadge = rep.arabic_trap ? '<span class="badge-trap">⚠️ فخ ترجمة عربية</span>' : '';
      const ruleBadge = rep.rule_tag ? `<span class="badge-rule-tag">${escapeHtml(rep.rule_tag)}</span>` : '';

      const rightArHtml = rep.right_ar
        ? `<span class="rep-right-ar" style="color: #059669; font-weight: 700;">(${escapeHtml(rep.right_ar)})</span>`
        : '';

      const explanation = rep.explanation_ar || rep.why || '';
      const whyHtml = explanation
        ? `<div class="rep-explanation" style="margin-top: 6px; color: #92400E; font-size: 0.92rem; font-weight: 600;">
             <span style="color: #B45309; font-weight: 700;">الشرح:</span> ${escapeHtml(explanation)}
           </div>`
        : '';

      let exampleBoxHtml = '';
      if (rep.example) {
        exampleBoxHtml = `
          <div class="rep-example-box" style="margin-top: 6px;">
            <div class="rep-example de-text" style="font-weight: 600; color: #1E293B; font-size: 0.95rem;">
              <span style="color: #D97706; font-weight: 700;">مثال:</span> ${escapeHtml(rep.example)}
            </div>
            ${rep.example_ar ? `
              <div class="rep-example-ar" style="font-size: 0.88rem; color: #059669;">
                <span style="font-weight: 700;">الترجمة:</span> ${escapeHtml(rep.example_ar)}
              </div>
            ` : ''}
          </div>
        `;
      }

      const wrongVal = rep.original || rep.wrong || '';
      const rightVal = rep.correction || rep.right || '';

      card.innerHTML = `
        <div class="rep-top-row" style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
          <div class="rep-words de-text" style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
            <span class="rep-wrong">${escapeHtml(wrongVal)}</span>
            <span style="color: #94A3B8;">➔</span>
            <span class="rep-right">${escapeHtml(rightVal)}</span>
            ${rightArHtml}
          </div>
          <div style="display: flex; gap: 6px; align-items: center; flex-wrap: wrap;">
            ${catBadge}
            ${trapBadge}
            ${ruleBadge}
          </div>
        </div>
        ${whyHtml}
        ${exampleBoxHtml}
        <div class="rep-actions" style="margin-top: 10px;">
          <button type="button" class="btn-icon-sm btn-speak-rep" title="استمع لنطق البديل والمثال">🔊</button>
          <button type="button" class="btn-icon-sm btn-copy-rep" title="نسخ البديل والترجمة">📋</button>
          <button type="button" class="btn-icon-sm btn-clip-rep" title="حفظ بالحافظة">📌</button>
          <button type="button" class="btn-chip btn-ask-rep">اسأل المساعد عن هذا الخطأ</button>
        </div>
      `;

      card.querySelector('.btn-speak-rep').onclick = () => speakGerman(rightVal || rep.example);
      card.querySelector('.btn-copy-rep').onclick = () => copyToClipboard(`${wrongVal} ➔ ${rightVal}${rep.right_ar ? ` (${rep.right_ar})` : ''} - ${explanation}`);
      card.querySelector('.btn-clip-rep').onclick = () => saveClipDirect(rightVal, rep.right_ar ? `${rep.right_ar} — ${explanation}` : explanation, rep.category);
      card.querySelector('.btn-ask-rep').onclick = () => {
        assistantQuestionInput.value = `لماذا استبدلنا "${wrongVal}" بـ "${rightVal}" في هذه الجملة؟`;
        sendAssistantQuestion();
        window.location.hash = '#sec-3';
      };

      replacementsContainer.appendChild(card);
    });
  }

  // Render Section 5: Grammar Radar B2/C1/C2 (Cyan Box - Cumulative across passage)
  function renderSection5() {
    if (!radarRulesContainer) return;
    radarRulesContainer.innerHTML = '';

    const allRules = [];
    state.sessionPassages.forEach((p) => {
      if (p.radarRules && p.radarRules.length > 0) {
        allRules.push(...p.radarRules);
      }
    });

    if (allRules.length === 0) {
      if (state.sessionPassages.length > 0) {
        const isDetailsPending = state.sessionPassages.some((p) => p.detailsLoading);
        radarRulesContainer.innerHTML = isDetailsPending
          ? `<div style="background:#FFFFFF; border:1px solid var(--sec5-border); border-radius:var(--radius-md); padding:10px 12px; color:#0891B2; font-weight:600; font-size:0.86rem;">
              ⏳ جاري تحليل قواعد B2–C2 والأمثلة السياقية بالخلفية...
             </div>`
          : `<div style="background:#FFFFFF; border:1px solid var(--sec5-border); border-radius:var(--radius-md); padding:12px; color:#0891B2;">
              لا توجد تراكيب نحوية متقدمة إضافية مرصودة في هذه الجملة.
             </div>`;
      }
      return;
    }

    allRules.forEach((rule) => {
      const item = document.createElement('div');
      item.className = 'rule-card';
      item.innerHTML = `
        <div class="rule-header">
          <span class="rule-name">${escapeHtml(rule.rule_name)}</span>
          <span class="rule-level">${escapeHtml(rule.level || 'B2')}</span>
        </div>
        <div class="rule-desc">${escapeHtml(rule.explanation)}</div>
        ${rule.example_de ? `
          <div class="rule-example-box">
            <div class="de-text" style="font-weight:600; color:#0F766E;">${escapeHtml(rule.example_de)}</div>
            ${rule.example_ar ? `<div style="font-size:0.8rem; color:#115E59;">${escapeHtml(rule.example_ar)}</div>` : ''}
          </div>` : ''}
      `;
      radarRulesContainer.appendChild(item);
    });

    // Refresh cumulative stats
    loadRadarStats();
  }

  async function loadRadarStats() {
    try {
      const res = await fetch('/api/radar');
      if (!res.ok) return;
      const data = await res.json();
      const categories = data.categories || [];

      let trapNoticeHtml = '';
      if (data.arabic_traps_count !== undefined) {
        trapNoticeHtml = `
          <div style="background: #FFFBEB; border: 1px solid #FDE68A; border-radius: 8px; padding: 8px 12px; margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between;">
            <span style="color: #92400E; font-weight: 700; font-size: 0.88rem;">⚠️ أفخاخ الترجمة من العربي المرصودة:</span>
            <span style="background: #F59E0B; color: #FFF; padding: 2px 8px; border-radius: 12px; font-weight: 800; font-size: 0.82rem;">${data.arabic_traps_count} فخ</span>
          </div>
        `;
      }

      let topRulesHtml = '';
      if (data.top_rule_tags && data.top_rule_tags.length > 0) {
        topRulesHtml = `
          <div style="margin-top: 12px; border-top: 1px dashed #A5F3FC; padding-top: 8px;">
            <div style="font-size: 0.82rem; font-weight: 700; color: #0891B2; margin-bottom: 6px;">🎯 أكثر القواعد المستهدفة:</div>
            <div style="display: flex; flex-wrap: wrap; gap: 6px;">
              ${data.top_rule_tags.slice(0, 6).map((t) => `<span style="background: #CFFAFE; color: #0E7490; padding: 3px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: 700;">${escapeHtml(t.rule_tag)} (${t.count})</span>`).join('')}
            </div>
          </div>
        `;
      }

      if (categories.length === 0 && !trapNoticeHtml) {
        radarStatsBars.innerHTML = '<p style="color:#155E75; font-size:0.85rem;">لا توجد إحصائيات تراكمية مسجلة بعد.</p>';
        return;
      }

      const barsHtml = categories
        .slice(0, 5)
        .map(
          (c) => `
          <div class="radar-stat-bar">
            <div class="stat-bar-label">
              <span>${escapeHtml(c.category === 'logic_l1' ? '🟠 منطق وترجمة حرفية' : (c.category === 'style' ? '🔵 أسلوب وتدفق' : '🔴 نحو وقواعد'))}</span>
              <span>${c.count} تكرار (${c.percentage}%)</span>
            </div>
            <div class="stat-bar-track">
              <div class="stat-bar-fill" style="width: ${c.percentage}%; ${c.category === 'logic_l1' ? 'background: #F97316;' : (c.category === 'style' ? 'background: #3B82F6;' : 'background: #EF4444;')}"></div>
            </div>
          </div>
        `
        )
        .join('');

      radarStatsBars.innerHTML = trapNoticeHtml + barsHtml + topRulesHtml;
    } catch (e) {
      console.warn('Failed to load radar stats:', e);
    }
  }

  // ============================================================================
  // Section 3: Saved Conversation Turns (/api/turns)
  // ============================================================================
  async function loadTurns() {
    if (!turnsList) return;
    try {
      const res = await fetch('/api/turns');
      if (!res.ok) return;
      const data = await res.json();
      const items = data.items || [];

      if (items.length === 0) {
        turnsList.innerHTML = `<p style="color: #059669; font-size: 0.85rem; padding: 6px 0;">لا توجد محادثات محفوظة بعد. اضغط "حفظ بالمحادثة +" لإضافتها هنا.</p>`;
        return;
      }

      turnsList.innerHTML = '';
      items.forEach((turn) => {
        const card = document.createElement('div');
        card.className = 'turn-card';
        card.innerHTML = `
          <div class="turn-text-block">
            <div class="turn-de de-text">${escapeHtml(turn.corrected_german)}</div>
            ${turn.arabic_meaning ? `<div class="turn-ar">${escapeHtml(turn.arabic_meaning)}</div>` : ''}
          </div>
          <div class="turn-actions">
            <button type="button" class="btn-icon-sm btn-speak-turn" title="استمع">🔊</button>
            <button type="button" class="btn-icon-sm btn-copy-turn" title="نسخ">📋</button>
            <button type="button" class="btn-icon-sm btn-clip-turn" title="حفظ بالحافظة">📌</button>
            <button type="button" class="btn-icon-sm btn-del-turn" title="حذف" style="color:#DC2626;">🗑️</button>
          </div>
        `;

        card.querySelector('.btn-speak-turn').onclick = () => speakGerman(turn.corrected_german);
        card.querySelector('.btn-copy-turn').onclick = () => copyToClipboard(turn.corrected_german);
        card.querySelector('.btn-clip-turn').onclick = () => saveClipDirect(turn.corrected_german, turn.arabic_meaning, 'Turn');
        card.querySelector('.btn-del-turn').onclick = async () => {
          await fetch(`/api/turns/${turn.id}`, { method: 'DELETE' });
          loadTurns();
          showToast('تم حذف الجملة من المحادثة.', 1800);
        };

        turnsList.appendChild(card);
      });
    } catch (e) {
      console.warn('Failed to load turns:', e);
    }
  }

  async function saveCurrentTurn() {
    const userSentence = mainInput.value.trim();
    let corrected = '';
    let arabicMeaning = '';
    let summaryAr = '';

    if (state.lastCorrection) {
      corrected = state.lastCorrection.corrected_text || userSentence;
      arabicMeaning = state.lastCorrection.arabic_meaning || '';
      summaryAr = state.lastCorrection.summary_ar || '';
    } else {
      corrected = userSentence;
    }

    if (!userSentence && !corrected) {
      showToast('يرجى كتابة أو تصحيح جملة أولاً.', 2000);
      return;
    }

    try {
      const res = await fetch('/api/turns', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_sentence: userSentence || corrected,
          corrected_german: corrected,
          arabic_meaning: arabicMeaning,
          is_correct: state.lastCorrection ? state.lastCorrection.is_correct : false,
          summary_ar: summaryAr,
        }),
      });

      if (res.ok) {
        loadTurns();
        showToast('✅ تم حفظ الجملة في سجل المحادثة بنجاح.', 2000);
      }
    } catch (e) {
      showToast('تعذر حفظ الجملة.', 2000);
    }
  }

  async function clearAllTurnsWithUndo() {
    try {
      const res = await fetch('/api/turns');
      const data = await res.json();
      state.deletedTurnsCache = data.items || [];

      if (state.deletedTurnsCache.length === 0) {
        showToast('سجل المحادثات فارغ بالفعل.', 2000);
        return;
      }

      await fetch('/api/turns', { method: 'DELETE' });
      loadTurns();

      showToast('🗑️ تم مسح سجل الجلسة.', 5000, async () => {
        // Undo Action
        if (state.deletedTurnsCache.length > 0) {
          await fetch('/api/turns/bulk', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ turns: state.deletedTurnsCache }),
          });
          loadTurns();
          showToast('✅ تم استرجاع المحادثات بنجاح.', 2000);
        }
      });
    } catch (e) {
      showToast('فشل مسح المحادثات.', 2000);
    }
  }

  // ============================================================================
  // Floating Selection Toolbar & Word Meaning Inspector
  // ============================================================================
  let showPopupForElement = null;

  function setupSelectionPopup() {
    let currentLookupWord = '';
    let currentLookupSentence = '';
    let currentLookupAbort = null;
    let selectionDebounceTimer = null;
    let lastAnchorRect = null;
    const COACH_QUICK_TRANS_KEY = 'coach_quick_trans_ctx_v1';
    const quickTransMemory = (() => {
      try {
        const raw = localStorage.getItem(COACH_QUICK_TRANS_KEY);
        const parsed = raw ? JSON.parse(raw) : {};
        return parsed && typeof parsed === 'object' ? parsed : {};
      } catch (_) {
        return {};
      }
    })();
    function hashShortStr(str) {
      let h = 2166136261;
      for (let i = 0; i < str.length; i++) {
        h ^= str.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      return (h >>> 0).toString(36);
    }
    function makeLookupCacheKey(word, sentence) {
      const w = (word || '').trim().toLowerCase();
      const s = (sentence || '').replace(/\s+/g, ' ').trim().toLowerCase();
      return s ? `${w}::${hashShortStr(s)}` : w;
    }
    function saveQuickTransLocal(key, payload) {
      if (!key || !payload || !payload.context_meaning_ar) return;
      quickTransMemory[key] = payload;
      try {
        const ks = Object.keys(quickTransMemory);
        if (ks.length > 400) delete quickTransMemory[ks[0]];
        localStorage.setItem(COACH_QUICK_TRANS_KEY, JSON.stringify(quickTransMemory));
      } catch (_) {}
    }

    function extractSentenceAroundOffsets(fullText, startOffset, endOffset) {
      const txt = String(fullText || '');
      if (!txt) return '';
      let s = Math.max(0, startOffset);
      let e = Math.min(txt.length, Math.max(s, endOffset));
      while (s > 0 && !/[.!?\n]/.test(txt[s - 1])) s--;
      while (e < txt.length && !/[.!?\n]/.test(txt[e])) e++;
      const sentence = txt.slice(s, e).replace(/\s+/g, ' ').trim();
      return sentence.length > 300 ? sentence.slice(0, 300).trim() : sentence;
    }

    function extractSentenceFromSelectionOrNode(node, selectedText) {
      const el = node && (node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement);
      if (node && node.nodeType === Node.TEXT_NODE && node.textContent) {
        const rawNode = node.textContent;
        const idx = rawNode.toLowerCase().indexOf((selectedText || '').toLowerCase());
        if (idx >= 0 && /[.!?\n]/.test(rawNode)) {
          return extractSentenceAroundOffsets(rawNode, idx, idx + selectedText.length);
        }
      }
      if (el) {
        const blockEl = el.closest('.de-text, .rendered-text, .clip-text, .turn-text, .example-box, p, li, .coach-card, div');
        if (blockEl) {
          const full = (blockEl.textContent || '').replace(/\s+/g, ' ').trim();
          if (full) {
            if (full.length <= 300 && !/[.!?]/.test(full)) return full;
            const idx = full.toLowerCase().indexOf((selectedText || '').toLowerCase());
            if (idx >= 0) return extractSentenceAroundOffsets(full, idx, idx + selectedText.length);
            return full.slice(0, 300).trim();
          }
        }
      }
      return '';
    }

    function renderMeaningInPopup(germanTerm, meaningObj, selectedWordRaw) {
      const cm = (meaningObj && (meaningObj.context_meaning_ar || meaningObj.meaning_ar || meaningObj.arabic_meaning)) || '—';
      const om = (meaningObj && meaningObj.other_meanings_ar) || '';
      const lemma = (meaningObj && meaningObj.lemma) || '';
      const isCtx = Boolean(meaningObj && meaningObj.is_contextual);

      if (selMeaningBox && selWordDe && selWordAr) {
        selMeaningBox.style.display = 'flex';
        selWordDe.textContent = germanTerm || selectedWordRaw;
        selWordAr.textContent = cm;
        if (selCtxBadge) {
          selCtxBadge.textContent = isCtx ? 'في السياق' : 'معنى عام';
          selCtxBadge.classList.toggle('is-fallback', !isCtx);
          selCtxBadge.style.display = 'inline-block';
        }
        if (selOtherMeanings) {
          const notes = [];
          if (om) notes.push(`معاني أخرى: ${om}`);
          if (lemma && lemma.toLowerCase() !== String(selectedWordRaw || '').trim().toLowerCase()) {
            notes.push(`الأصل: ${lemma}`);
          }
          if (notes.length > 0) {
            selOtherMeanings.textContent = notes.join('  •  ');
            selOtherMeanings.style.display = 'block';
          } else {
            selOtherMeanings.textContent = '';
            selOtherMeanings.style.display = 'none';
          }
        }
        repositionPopupIfVisible();
      }
    }

    // Helper: Position popup near bounding rect with accurate multi-line viewport clamping
    function positionPopupAtRect(rect) {
      if (!rect || (rect.width === 0 && rect.height === 0)) return;
      lastAnchorRect = rect;

      const wasShown = selectionPopup.classList.contains('show');
      if (!wasShown) {
        selectionPopup.style.visibility = 'hidden';
        selectionPopup.classList.add('show');
      }

      const popupWidth = selectionPopup.offsetWidth || 340;
      const popupHeight = selectionPopup.offsetHeight || 76;
      const vw = window.innerWidth || document.documentElement.clientWidth || 1024;
      let left = rect.left + rect.width / 2;
      const minLeft = (popupWidth / 2) + 12;
      const maxLeft = vw - (popupWidth / 2) - 12;
      left = Math.max(minLeft, Math.min(left, Math.max(minLeft, maxLeft)));

      let top = rect.top + window.scrollY - 8;
      let transform = 'translate(-50%, -100%)';

      // If too close to viewport top for full multi-line height, flip cleanly below selection
      if (rect.top < (popupHeight + 16)) {
        top = rect.bottom + window.scrollY + 8;
        transform = 'translate(-50%, 0)';
      }

      selectionPopup.style.left = `${Math.round(left)}px`;
      selectionPopup.style.top = `${Math.round(top)}px`;
      selectionPopup.style.transform = transform;
      selectionPopup.style.visibility = 'visible';
    }

    function repositionPopupIfVisible() {
      if (selectionPopup.classList.contains('show') && lastAnchorRect) {
        positionPopupAtRect(lastAnchorRect);
      }
    }

    // Helper: Fetch contextual Arabic meaning for word or phrase
    async function fetchMeaningForPopup(rawText, rawContext = '') {
      const text = (rawText || '').trim();
      const contextSentence = String(rawContext || '').replace(/\s+/g, ' ').trim().slice(0, 300);
      if (!text || !/[a-zA-ZäöüÄÖÜß]/.test(text)) {
        if (selMeaningBox) selMeaningBox.style.display = 'none';
        return;
      }

      // Cancel prior in-flight request
      if (currentLookupAbort) {
        currentLookupAbort.abort();
      }
      currentLookupAbort = new AbortController();

      currentLookupWord = text;
      currentLookupSentence = contextSentence;
      state.currentSelectedWord = text;
      state.currentSelectedMeaning = '';

      if (selMeaningBox && selWordDe && selWordAr) {
        selMeaningBox.style.display = 'flex';
        selWordDe.textContent = text;
        selWordAr.innerHTML = '<span class="sel-meaning-loading">⏳ جاري الترجمة بالسياق...</span>';
        if (selCtxBadge) selCtxBadge.style.display = 'none';
        if (selOtherMeanings) selOtherMeanings.style.display = 'none';
        repositionPopupIfVisible();
      }

      const cleanLower = text.toLowerCase();
      const hasMultiWordCtx = contextSentence.split(' ').filter(Boolean).length >= 2;
      const cacheKey = makeLookupCacheKey(text, hasMultiWordCtx ? contextSentence : '');

      // 1. Instant 0ms localStorage + memory cache hit (keyed by word + sentence hash)
      if (quickTransMemory[cacheKey]) {
        const cachedObj = quickTransMemory[cacheKey];
        const cm = cachedObj.context_meaning_ar || '';
        state.currentSelectedMeaning = cm;
        renderMeaningInPopup(text, cachedObj, text);
        return;
      }

      // 2. Fallback hint from last correction errors (used only if API fails when multi-word context exists)
      let fastMeaning = '';
      if (state.lastCorrection && state.lastCorrection.errors) {
        const found = state.lastCorrection.errors.find(
          (err) => (err.original && err.original.toLowerCase() === cleanLower) ||
                   (err.correction && err.correction.toLowerCase() === cleanLower)
        );
        if (found) {
          fastMeaning = found.right_ar || found.explanation_ar || '';
        }
      }
      if (!hasMultiWordCtx && fastMeaning) {
        const obj = { context_meaning_ar: fastMeaning, other_meanings_ar: '', lemma: '', is_contextual: false };
        saveQuickTransLocal(cacheKey, obj);
        state.currentSelectedMeaning = fastMeaning;
        renderMeaningInPopup(text, obj, text);
        return;
      }

      // 3. Context-aware Groq-first + SQLite cache + free fallback endpoint (ZERO Gemini)
      beginLiveInteractive();
      const timeoutId = setTimeout(() => {
        try { if (currentLookupAbort) currentLookupAbort.abort(); } catch (_) {}
      }, 5500);
      try {
        const res = await fetch('/api/translate/quick', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, context_sentence: hasMultiWordCtx ? contextSentence : '' }),
          signal: currentLookupAbort.signal,
        });

        if (res.ok) {
          const data = await res.json();
          if (currentLookupWord === text) {
            const germanTerm = data.text || text;
            learnGenderFromGermanTerm(germanTerm);
            const rawAr = (data.context_meaning_ar || data.meaning_ar || data.arabic_meaning || '').trim();
            const finalAr = rawAr || fastMeaning || '';
            state.currentSelectedMeaning = finalAr;
            const viewObj = {
              context_meaning_ar: finalAr || '—',
              other_meanings_ar: (data.other_meanings_ar || '').trim(),
              lemma: (data.lemma || '').trim(),
              is_contextual: Boolean(data.is_contextual && rawAr),
            };
            if (rawAr) saveQuickTransLocal(cacheKey, viewObj);
            renderMeaningInPopup(germanTerm, viewObj, text);

            // Sync with Section 3 inspector if open/available
            if (inspWordDe && inspWordAr && wordInspector) {
              inspWordDe.textContent = germanTerm;
              inspWordAr.textContent = viewObj.context_meaning_ar && viewObj.context_meaning_ar !== '—'
                ? `— ${viewObj.context_meaning_ar}`
                : '';
              wordInspector.classList.add('show');
            }
          }
        } else if (res.status === 429 && selMeaningBox && selWordDe && selWordAr) {
          selWordDe.textContent = text;
          selWordAr.textContent = '⏳ الحد المؤقت — أعد المحاولة بعد لحظات';
          repositionPopupIfVisible();
        } else if (fastMeaning) {
          state.currentSelectedMeaning = fastMeaning;
          renderMeaningInPopup(text, { context_meaning_ar: fastMeaning, other_meanings_ar: '', lemma: '', is_contextual: false }, text);
        }
      } catch (err) {
        if (err.name === 'AbortError') return;
        if (fastMeaning) {
          state.currentSelectedMeaning = fastMeaning;
          renderMeaningInPopup(text, { context_meaning_ar: fastMeaning, other_meanings_ar: '', lemma: '', is_contextual: false }, text);
        }
      } finally {
        clearTimeout(timeoutId);
        endLiveInteractive();
      }
    }

    // Helper: Find exact word under point (x, y) for single clicks
    function getWordRangeAtPoint(x, y) {
      let range = null;
      let textNode = null;
      let offset = 0;

      if (document.caretRangeFromPoint) {
        range = document.caretRangeFromPoint(x, y);
        if (range) {
          textNode = range.startContainer;
          offset = range.startOffset;
        }
      } else if (document.caretPositionFromPoint) {
        const pos = document.caretPositionFromPoint(x, y);
        if (pos) {
          textNode = pos.offsetNode;
          offset = pos.offset;
          range = document.createRange();
          range.setStart(textNode, offset);
          range.setEnd(textNode, offset);
        }
      }

      if (!textNode || textNode.nodeType !== Node.TEXT_NODE) {
        return null;
      }

      const text = textNode.textContent;
      if (!text || offset < 0 || offset > text.length) {
        return null;
      }

      const isWordChar = (ch) => /[\p{L}\p{M}\-]/u.test(ch);

      let start = offset;
      let end = offset;
      if (start > 0 && !isWordChar(text[start]) && isWordChar(text[start - 1])) {
        start--;
        end--;
      }

      if (!isWordChar(text[start])) {
        return null;
      }

      while (start > 0 && isWordChar(text[start - 1])) {
        start--;
      }
      while (end < text.length && isWordChar(text[end])) {
        end++;
      }

      const word = text.slice(start, end).trim();
      const cleanWord = word.replace(/^[^\p{L}\p{M}]+|[^\p{L}\p{M}]+$/gu, '');
      if (!cleanWord || cleanWord.length < 1) {
        return null;
      }

      const wordRange = document.createRange();
      wordRange.setStart(textNode, start);
      wordRange.setEnd(textNode, end);

      return { word: cleanWord, range: wordRange, textNode };
    }

    showPopupForElement = (el, word) => {
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const targetWord = word || el.textContent;
      const contextSentence = extractSentenceFromSelectionOrNode(el, targetWord);
      positionPopupAtRect(rect);
      fetchMeaningForPopup(targetWord, contextSentence);
    };

    // 1. Selection Handler (Drag / Highlight anywhere)
    document.addEventListener('selectionchange', () => {
      clearTimeout(selectionDebounceTimer);
      selectionDebounceTimer = setTimeout(() => {
        let text = '';
        let rect = null;
        let contextSentence = '';

        const selection = window.getSelection();
        if (selection && !selection.isCollapsed && selection.toString().trim()) {
          text = selection.toString().trim();
          try {
            const range = selection.getRangeAt(0);
            rect = range.getBoundingClientRect();
            contextSentence = extractSentenceFromSelectionOrNode(range.commonAncestorContainer, text);
          } catch (_) {}
        } else if (document.activeElement === mainInput) {
          const sStart = mainInput.selectionStart;
          const sEnd = mainInput.selectionEnd;
          if (sStart !== sEnd) {
            text = mainInput.value.substring(sStart, sEnd).trim();
            rect = mainInput.getBoundingClientRect();
            contextSentence = extractSentenceAroundOffsets(mainInput.value, sStart, sEnd);
          }
        }

        if (!text || !rect || (rect.width === 0 && rect.height === 0)) {
          return;
        }

        positionPopupAtRect(rect);
        fetchMeaningForPopup(text, contextSentence);
      }, 150);
    });

    // 2. Click Handler (Single Click / Tap on ANY word anywhere, including clips/notes)
    document.addEventListener('click', (e) => {
      // Ignore clicks inside the selection popup itself
      if (selectionPopup && selectionPopup.contains(e.target)) {
        return;
      }

      // Ignore clicks on interactive controls (buttons, links, inputs, icons)
      if (e.target.closest('button, input, textarea, a, select, [role="button"], .btn-icon-sm, .nav-btn, .tab-btn')) {
        selectionPopup.classList.remove('show');
        return;
      }

      // If user has an existing active multi-character text selection, don't dismiss
      const selection = window.getSelection();
      const selText = selection ? selection.toString().trim() : '';
      if (selText.length > 1) {
        return;
      }

      // Check if user clicked directly on a word in any section or clip
      const wordInfo = getWordRangeAtPoint(e.clientX, e.clientY);
      if (wordInfo && wordInfo.word) {
        const rect = wordInfo.range.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          try {
            selection.removeAllRanges();
            selection.addRange(wordInfo.range);
          } catch (_) {}

          const contextSentence = extractSentenceFromSelectionOrNode(wordInfo.textNode, wordInfo.word);
          positionPopupAtRect(rect);
          fetchMeaningForPopup(wordInfo.word, contextSentence);
          if (/[a-zA-ZäöüÄÖÜß]/.test(wordInfo.word)) {
            speakGerman(wordInfo.word);
          }
          return;
        }
      }

      // Clicked on empty area: hide popup
      selectionPopup.classList.remove('show');
      if (selMeaningBox) selMeaningBox.style.display = 'none';
    });

    // Button actions
    selBtnCopy.onclick = () => {
      const selected = state.currentSelectedWord || window.getSelection().toString().trim();
      if (selected) copyToClipboard(selected);
      selectionPopup.classList.remove('show');
    };

    selBtnClip.onclick = () => {
      const selected = state.currentSelectedWord || window.getSelection().toString().trim();
      const meaning = state.currentSelectedMeaning || '';
      if (selected) saveClipDirect(selected, meaning, '', false);
      selectionPopup.classList.remove('show');
    };

    if (selBtnSpecial) {
      selBtnSpecial.onclick = () => {
        const selected = state.currentSelectedWord || window.getSelection().toString().trim();
        const meaning = state.currentSelectedMeaning || '';
        if (selected) saveClipDirect(selected, meaning, '', true);
        selectionPopup.classList.remove('show');
      };
    }

    selBtnSpeak.onclick = () => {
      const selected = state.currentSelectedWord || window.getSelection().toString().trim();
      if (selected) speakGerman(selected);
    };

    selBtnAsk.onclick = () => {
      const selected = state.currentSelectedWord || window.getSelection().toString().trim();
      if (selected) {
        assistantQuestionInput.value = `ما معنى واستخدام هذا التعبير: "${selected}"؟`;
        sendAssistantQuestion();
      }
      selectionPopup.classList.remove('show');
      window.location.hash = '#sec-3';
    };
  }

  // ============================================================================
  // Live Interactive Priority & Clean Assistant Error Helpers
  // ============================================================================
  let liveInteractiveActive = 0;
  let lastLiveInteractiveTs = 0;
  function beginLiveInteractive() {
    liveInteractiveActive++;
    lastLiveInteractiveTs = Date.now();
  }
  function endLiveInteractive() {
    liveInteractiveActive = Math.max(0, liveInteractiveActive - 1);
    lastLiveInteractiveTs = Date.now();
  }
  function isLiveInteractiveBusy() {
    return liveInteractiveActive > 0 || (Date.now() - lastLiveInteractiveTs) < 6000;
  }

  const RATE_LIMIT_CLEAN_AR = '⏳ وصلنا للحد المجاني المؤقت للطلبات (15 طلب/دقيقة). انتظر بضع ثوانٍ ثم اضغط إعادة المحاولة.';
  function isRateLimitMessage(statusCode, rawMsg) {
    if (statusCode === 429) return true;
    const s = String(rawMsg || '').toUpperCase();
    return s.includes('429') || s.includes('RESOURCE_EXHAUSTED') || s.includes('QUOTA') || s.includes('الحد المجاني');
  }
  function formatCleanAssistantError(statusCode, rawMsg) {
    if (isRateLimitMessage(statusCode, rawMsg)) return RATE_LIMIT_CLEAN_AR;
    const s = String(rawMsg || '').trim();
    if (!s || s.includes('{') || s.includes('Assistant error:') || s.includes('Traceback')) {
      return '⚠️ تعذر الاتصال بالمساعد الذكي مؤقتاً. اضغط إعادة المحاولة.';
    }
    return `⚠️ ${s}`;
  }

  // ============================================================================
  // Section 3: AI Assistant Q&A (/api/ask)
  // ============================================================================
  async function sendAssistantQuestion(overrideQ, opts = {}) {
    const q = String(typeof overrideQ === 'string' ? overrideQ : assistantQuestionInput.value).trim();
    if (!q) return;

    const currentSentence = state.lastCorrection ? state.lastCorrection.corrected_text : mainInput.value.trim();

    // Render Question Bubble
    if (!opts.skipUserBubble) {
      const qBubble = document.createElement('div');
      qBubble.className = 'chat-bubble q';
      qBubble.textContent = q;
      assistantChatList.appendChild(qBubble);
      assistantQuestionInput.value = '';
      assistantChatList.scrollTop = assistantChatList.scrollHeight;
    }

    // Loading indicator
    const aBubble = document.createElement('div');
    aBubble.className = 'chat-bubble a';
    aBubble.textContent = 'جاري التفكير... ⏳';
    assistantChatList.appendChild(aBubble);

    beginLiveInteractive();
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, current_sentence: currentSentence }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        const cleanMsg = formatCleanAssistantError(res.status, errBody.detail || errBody.error || '');
        aBubble.innerHTML = `<div style="color:#92400E; font-weight:700;">${escapeHtml(cleanMsg)}</div><button type="button" class="assistant-retry-btn" data-retry-main-q="${escapeHtml(q)}">🔄 إعادة المحاولة</button>`;
        const rBtn = aBubble.querySelector('[data-retry-main-q]');
        if (rBtn) {
          rBtn.onclick = () => {
            aBubble.remove();
            sendAssistantQuestion(q, { skipUserBubble: true });
          };
        }
        return;
      }

      const data = await res.json();
      let html = `<div>${escapeHtml(data.answer_ar)}</div>`;
      if (data.german_highlight) {
        html += `<div class="de-text" style="font-weight:700; color:#065F46; margin-top:4px;">✨ ${escapeHtml(data.german_highlight)}</div>`;
      }
      if (data.examples && data.examples.length > 0) {
        html += `<ul style="margin:6px 16px 0 0; font-size:0.85rem;" class="de-text">`;
        data.examples.forEach((ex) => (html += `<li>${escapeHtml(ex)}</li>`));
        html += `</ul>`;
      }
      aBubble.innerHTML = html;
      assistantChatList.scrollTop = assistantChatList.scrollHeight;
    } catch (e) {
      const cleanMsg = formatCleanAssistantError(0, e && e.message ? e.message : '');
      aBubble.innerHTML = `<div style="color:#92400E; font-weight:700;">${escapeHtml(cleanMsg)}</div><button type="button" class="assistant-retry-btn" data-retry-main-q="${escapeHtml(q)}">🔄 إعادة المحاولة</button>`;
      const rBtn = aBubble.querySelector('[data-retry-main-q]');
      if (rBtn) {
        rBtn.onclick = () => {
          aBubble.remove();
          sendAssistantQuestion(q, { skipUserBubble: true });
        };
      }
    } finally {
      endLiveInteractive();
    }
  }

  // ============================================================================
  // Section 6: Persistent Smart Clips (/api/clips)
  // ============================================================================
  function broadcastClipsUpdate() {
    try { localStorage.setItem('german_clips_updated', String(Date.now())); } catch (_) {}
    try {
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: 'de_coach_clips_updated' }, window.location.origin);
      }
    } catch (_) {}
  }

  function cleanSpokenStreetAlt(raw) {
    return String(raw || '').replace(/\s*\/\s*/g, ', ').replace(/\.{3}/g, ' ').replace(/\s+/g, ' ').trim();
  }

  function formatMixedArabicHTML(raw) {
    let s = String(raw || '').trim();
    if (!s) return '';
    s = s.replace(/([\u0600-\u06FF])([A-Za-z\u00C0-\u017F])/g, '$1 $2')
         .replace(/([A-Za-z\u00C0-\u017F])([\u0600-\u06FF])/g, '$1 $2')
         .replace(/\bspruch\s+haben\b/gi, 'Anspruch haben');
    const rx = /[A-Za-z\u00C0-\u017F][A-Za-z\u00C0-\u017F0-9\s/+._()'’-]*/g;
    let out = '';
    let last = 0;
    let m;
    while ((m = rx.exec(s)) !== null) {
      if (m.index > last) out += escapeHtml(s.slice(last, m.index));
      const chunk = m[0].trim();
      const idx = m[0].indexOf(chunk);
      const lead = m[0].slice(0, idx);
      const trail = m[0].slice(idx + chunk.length);
      out += escapeHtml(lead) + `<bdi class="bidi-de" dir="ltr">${escapeHtml(chunk)}</bdi>` + escapeHtml(trail);
      last = m.index + m[0].length;
    }
    if (last < s.length) out += escapeHtml(s.slice(last));
    return out;
  }

  const activeClipSwappedSyn = new Map();

  function isUsageMetaV6Complete(meta) {
    if (!meta || meta.usage_schema_version !== 7) return false;
    if (!meta.quick_example || !meta.quick_example_ar) return false;
    if (meta.street_mode !== 'original_is_natural') {
      const alt = String(meta.street_alternative || '').trim();
      if (!alt || alt.includes('...')) return false;
      const hpos = String(meta.headword_pos || '').trim();
      const apos = String(meta.street_alt_pos || '').trim();
      if (hpos && apos && hpos !== apos) return false;
      if (!meta.work_vs_street || !meta.work_vs_street.work_use_ar || !meta.work_vs_street.street_use_ar) return false;
      if (!meta.street_example || !meta.street_example_ar) return false;
    }
    return true;
  }

  function isSynonymMetaComplete(clip) {
    if (!clip || !Array.isArray(clip.synonyms) || clip.synonyms.length === 0) return true;
    const metaList = clip.synonym_meta;
    if (!Array.isArray(metaList) || metaList.length !== clip.synonyms.length) return false;
    const byLow = new Map(metaList.map((m) => [String(m && m.word || '').trim().toLowerCase(), m]));
    return clip.synonyms.every((s) => {
      const m = byLow.get(String(s || '').trim().toLowerCase());
      if (!m || (m.schema_version !== 2 && m.schema_version !== 3)) return false;
      if (!String(m.meaning_ar || '').trim()) return false;
      if (typeof m.match_pct !== 'number' || m.match_pct < 10 || m.match_pct > 100 || !m.register) return false;
      if (typeof m.same_pos !== 'boolean' || typeof m.fits_main_sentence !== 'boolean') return false;
      if (m.fits_main_sentence && (!String(m.swapped_example || '').trim() || !String(m.swapped_example_ar || '').trim())) return false;
      if (!m.fits_main_sentence && !String(m.diff_ar || '').trim()) return false;
      if (m.match_pct < 95 && !String(m.diff_ar || '').trim()) return false;
      return true;
    });
  }

  function normalizeCoachSynKey(raw) {
    return String(raw || '')
      .replace(/[\u0600-\u06FF]+/g, ' ')
      .replace(/\([^)]*\)/g, ' ')
      .replace(/\+\s*(?:AKK|DAT|GEN|A|D|G)\b/gi, ' ')
      .replace(/[,;:.!?،]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim()
      .toLowerCase();
  }

  function renderClipSynonymsHTML(clip) {
    const rawList = Array.isArray(clip && clip.synonyms) ? clip.synonyms.filter((s) => String(s || '').trim()) : [];
    if (rawList.length === 0) return '';
    const byLow = new Map();
    const byNorm = new Map();
    (Array.isArray(clip.synonym_meta) ? clip.synonym_meta : []).forEach((m) => {
      if (!m || !m.word) return;
      const w = String(m.word).trim();
      const low = w.toLowerCase();
      if (low && !byLow.has(low)) byLow.set(low, m);
      const norm = normalizeCoachSynKey(w);
      if (norm && !byNorm.has(norm)) byNorm.set(norm, m);
    });
    const list = rawList
      .map((s, idx) => {
        const cleanS = String(s).trim();
        return { s: cleanS, idx, meta: byLow.get(cleanS.toLowerCase()) || byNorm.get(normalizeCoachSynKey(cleanS)) };
      })
      .sort((a, b) => {
        const af = a.meta && a.meta.fits_main_sentence === true && a.meta.swapped_example ? 1 : 0;
        const bf = b.meta && b.meta.fits_main_sentence === true && b.meta.swapped_example ? 1 : 0;
        if (bf !== af) return bf - af;
        const ap = a.meta && typeof a.meta.match_pct === 'number' ? a.meta.match_pct : -1;
        const bp = b.meta && typeof b.meta.match_pct === 'number' ? b.meta.match_pct : -1;
        if (bp !== ap) return bp - ap;
        return a.idx - b.idx;
      });
    const regDisplay = {
      street: { cls: 'syn-reg-street', label: '🗣️ شارع' },
      work: { cls: 'syn-reg-work', label: '💼 عمل' },
      both: { cls: 'syn-reg-both', label: '⚖️ شارع وعمل' },
    };
    const activeSwap = clip && clip.id ? activeClipSwappedSyn.get(clip.id) : null;
    const chipsHtml = list.map((entry) => {
      const synText = entry.s;
      const meta = entry.meta;
      let meaningArHtml = '';
      let microStrip = '';
      if (meta && typeof meta.match_pct === 'number') {
        const pct = meta.match_pct;
        const pctCls = pct >= 95 ? 'syn-pct-high' : (pct >= 75 ? 'syn-pct-mid' : 'syn-pct-low');
        const regInfo = regDisplay[meta.register] || regDisplay.both;
        const meaningAr = String(meta.meaning_ar || '').trim();
        const whenAr = String(meta.when_short_ar || '').trim();
        if (meaningAr || whenAr) {
          meaningArHtml = `<div class="syn-meaning-ar" dir="rtl">${escapeHtml(meaningAr)}${whenAr ? ` <span class="syn-when-ar">(${escapeHtml(whenAr)})</span>` : ''}</div>`;
        }
        const diffText = String(meta.diff_ar || '').trim();
        const diffBtn = diffText
          ? `<button type="button" class="syn-diff-btn" data-syn-diff="${escapeHtml(diffText)}" data-syn-word="${escapeHtml(synText)}" title="${escapeHtml(diffText)}">ⓘ</button>`
          : '';
        let fitControlHtml = '';
        const isActive = Boolean(activeSwap && activeSwap.synWord && activeSwap.synWord.toLowerCase() === synText.toLowerCase());
        if (meta.fits_main_sentence === true && meta.swapped_example) {
          fitControlHtml = `<button type="button" class="syn-swap-btn${isActive ? ' active' : ''}" data-syn-swap-word="${escapeHtml(synText)}" data-syn-swap-mode="swap" data-swapped-de="${escapeHtml(String(meta.swapped_example || '').trim())}" data-swapped-ar="${escapeHtml(String(meta.swapped_example_ar || '').trim())}" title="جرّب هذا المرادف مكان الكلمة في المثال">🔁 تركب هنا</button>`;
        } else if (meta.fits_main_sentence === false && meta.own_example) {
          fitControlHtml = `<button type="button" class="syn-own-btn${isActive ? ' active' : ''}" data-syn-swap-word="${escapeHtml(synText)}" data-syn-swap-mode="own" data-swapped-de="${escapeHtml(String(meta.own_example || '').trim())}" data-swapped-ar="${escapeHtml(String(meta.own_example_ar || '').trim())}" title="عرض مثال حقيقي من سياق هذا المرادف نفسه">⚠️ لسياق تاني</button>`;
        } else if (meta.fits_main_sentence === false) {
          fitControlHtml = `<span class="syn-other-ctx-pill" title="${escapeHtml(diffText || 'يُستخدم في سياق مختلف')}">⚠️ لسياق آخر</span>`;
        }
        microStrip = `
          <div class="syn-chip-meta">
            <span class="syn-pct-badge ${pctCls}">${pct}%</span>
            <span class="syn-reg-badge ${regInfo.cls}">${regInfo.label}</span>
            ${diffBtn}
            ${fitControlHtml}
          </div>
        `;
      }
      return `
        <div class="syn-chip">
          <button type="button" class="syn-chip-top de-text" data-speak-clip-syn="${escapeHtml(synText)}" title="اضغط لسماع النطق">
            <span>${escapeHtml(synText)}</span>
            <span style="font-size:0.65rem; opacity:0.7;">🔊</span>
          </button>
          ${meaningArHtml}
          ${microStrip}
        </div>
      `;
    }).join('');
    return `
      <div style="font-size:0.85rem; margin-bottom:6px;">
        <strong>مرادفات:</strong>
        <div class="syn-chips-wrap">${chipsHtml}</div>
        <div class="syn-diff-popover"></div>
        <div class="syn-clip-swap-preview"></div>
      </div>
    `;
  }

  const _STARTER_STOPWORDS = new Set(['der', 'die', 'das', 'sich', 'ein', 'eine', 'auf', 'mit', 'von', 'für', 'bei', 'nach', 'über', 'aus', 'vor', 'zur', 'zum', 'und', 'oder', 'akk', 'dat', 'gen', 'nom']);

  function extractStarterTargetTokens(wordText) {
    const cleaned = String(wordText || '')
      .replace(/\([^)]*\)/g, ' ')
      .replace(/\+\s*(?:A|D|G|Akk|Dat|Gen)\b/gi, ' ')
      .replace(/[/,]/g, ' ')
      .trim();
    const rawTokens = cleaned.split(/\s+/).map((t) => t.replace(/^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$/g, '')).filter(Boolean);
    const tokens = [];
    for (const t of rawTokens) {
      const low = t.toLowerCase();
      if (low.length >= 3 && !_STARTER_STOPWORDS.has(low)) {
        tokens.push(low);
      }
    }
    return Array.from(new Set(tokens)).sort((a, b) => b.length - a.length);
  }

  const _COACH_SEP_PREFIXES = [
    'zusammen', 'zurück', 'weiter', 'hinein', 'herein', 'heraus', 'hinaus',
    'vorbei', 'voran', 'fest', 'nach', 'auf', 'aus', 'bei', 'ein', 'her',
    'hin', 'los', 'mit', 'vor', 'weg', 'ab', 'an', 'zu',
  ];
  const _COACH_NON_SEP = new Set(['arbeiten', 'antworten', 'atmen', 'altern', 'ahnen', 'angeln', 'ankern', 'einigen', 'zufrieden', 'zusammen']);

  function _buildCoachStemPattern(stem) {
    let esc = stem.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    if (esc.includes('nehm')) esc = esc.replace('nehm', '(?:nehm|nimm)');
    else if (esc.includes('seh')) esc = esc.replace('seh', '(?:seh|sieh)');
    else if (esc.includes('geb')) esc = esc.replace('geb', '(?:geb|gib)');
    else if (esc.includes('tret')) esc = esc.replace('tret', '(?:tret|tritt)');
    else esc = esc.replace(/au/i, '(?:au|äu)').replace(/a(?![eiu])/i, '(?:a|ä)').replace(/o(?![eu])/i, '(?:o|ö)');
    return esc;
  }

  function extractStarterTargetParts(wordText) {
    const raw = String(wordText || '');
    const splitPrefixes = [];
    const stemParts = [];
    const slashRx = /([A-Za-zÄÖÜäöüß]+)\s*\/\s*([A-Za-zÄÖÜäöüß]+)/g;
    let sm;
    while ((sm = slashRx.exec(raw)) !== null) {
      const pref = sm[1].toLowerCase();
      const verb = sm[2].toLowerCase();
      if (pref.length >= 2) splitPrefixes.push(pref);
      if (verb.length >= 3) {
        const vStem = verb.length >= 6 ? verb.slice(0, verb.length - 2) : (verb.endsWith('en') ? verb.slice(0, -2) : verb);
        if (vStem.length >= 3) stemParts.push(_buildCoachStemPattern(vStem));
      }
    }
    const tokens = extractStarterTargetTokens(raw);
    for (const t of tokens) {
      const stem = t.length >= 6 ? t.slice(0, t.length - 2) : t;
      stemParts.push(_buildCoachStemPattern(stem));
      if (!_COACH_NON_SEP.has(t) && !t.endsWith('ieren') && /(?:en|ern|eln)$/.test(t)) {
        for (const p of _COACH_SEP_PREFIXES) {
          if (t.startsWith(p) && t.length - p.length >= 5) {
            const rest = t.slice(p.length);
            if (!rest.startsWith('ge') && !rest.startsWith('zu')) {
              splitPrefixes.push(p);
              const rStem = rest.length >= 6 ? rest.slice(0, rest.length - 2) : (rest.endsWith('en') ? rest.slice(0, -2) : rest);
              if (rStem.length >= 3) stemParts.push(_buildCoachStemPattern(rStem));
            }
            break;
          }
        }
      }
    }
    return {
      stemParts: Array.from(new Set(stemParts)),
      splitPrefixes: Array.from(new Set(splitPrefixes)),
    };
  }

  function highlightStarterTargetHTML(sentence, targetWord) {
    const genderHtml = renderTokenizedGermanWithGenders(String(sentence || ''));
    const { stemParts, splitPrefixes } = extractStarterTargetParts(targetWord);
    if (!stemParts.length && !splitPrefixes.length) return genderHtml;
    const stemRx = stemParts.length
      ? new RegExp(`([A-Za-zÄÖÜäöüß]*(?:${stemParts.join('|')})[A-Za-zÄÖÜäöüß]*)`, 'gi')
      : null;
    const prefEsc = splitPrefixes.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    const prefRx = prefEsc.length
      ? new RegExp(`(^|[^A-Za-zÄÖÜäöüß])(${prefEsc.join('|')})(?=[.,!?;:]*(?:\\s+(?:und|oder|aber|denn|dass|weil|wenn|als|ob|damit)\\b|\\s*$))`, 'gi')
      : null;
    return genderHtml.split(/(<[^>]+>)/g).map((seg) => {
      if (!seg || seg.startsWith('<')) return seg;
      let out = seg;
      if (stemRx) out = out.replace(stemRx, '<span class="starter-target-mark">$1</span>');
      if (prefRx) out = out.replace(prefRx, '$1<span class="starter-target-mark">$2</span>');
      return out;
    }).join('');
  }

  function renderStarterExampleHTML(clipOrWord) {
    if (!clipOrWord) return '';
    const meta = clipOrWord.usage_meta;
    const exDe = meta && typeof meta.quick_example === 'string' ? meta.quick_example.trim() : '';
    const exAr = meta && typeof meta.quick_example_ar === 'string' ? meta.quick_example_ar.trim() : '';
    if (!exDe) return '';
    const swapState = clipOrWord.id ? activeClipSwappedSyn.get(clipOrWord.id) : null;
    if (swapState && swapState.swappedDe) {
      const isOwnMode = swapState.mode === 'own';
      const boxStyle = isOwnMode ? 'border-color:#fde68a; background:#fffbeb;' : 'border-color:#6ee7b7; background:#ecfdf5;';
      const barStyle = isOwnMode ? ' style="color:#92400e;"' : '';
      const modeLabel = isOwnMode ? '⚠️ مثال لسياق مختلف:' : '🔁 بالمرادف:';
      return `
        <div class="starter-ex-box" style="${boxStyle}">
          <div class="starter-swap-bar"${barStyle}>
            <span>${modeLabel} <bdi class="bidi-de de-text" dir="ltr">${escapeHtml(swapState.synWord)}</bdi></span>
            <button type="button" class="starter-reset-btn" data-clip-reset="${clipOrWord.id}" title="الرجوع للجملة الأصلية">↩️ الأصلية</button>
          </div>
          <div class="starter-ex-de-row">
            <button type="button" class="starter-ex-speak" data-speak-alt="${escapeHtml(cleanSpokenStreetAlt(swapState.swappedDe))}" title="استمع">🔊</button>
            <span class="starter-ex-de de-text" dir="ltr">${highlightStarterTargetHTML(swapState.swappedDe, swapState.synWord)}</span>
          </div>
          ${swapState.swappedAr ? `<div class="starter-ex-ar">${formatMixedArabicHTML(swapState.swappedAr)}</div>` : ''}
        </div>
      `;
    }
    const targetText = clipOrWord.text || clipOrWord.german_word || '';
    return `
      <div class="starter-ex-box">
        <div class="starter-ex-de-row">
          <button type="button" class="starter-ex-speak" data-speak-alt="${escapeHtml(cleanSpokenStreetAlt(exDe))}" title="استمع للمثال">🔊</button>
          <span class="starter-ex-de de-text" dir="ltr">${highlightStarterTargetHTML(exDe, targetText)}</span>
        </div>
        ${exAr ? `<div class="starter-ex-ar">${formatMixedArabicHTML(exAr)}</div>` : ''}
      </div>
    `;
  }

  function stripLeadingWarningPrefix(raw) {
    return String(raw || '')
      .replace(/^(?:⚠️\s*)?(?:فرق\s*المعنى|تنبيه\s*المعنى|تنبيه|ملاحظة)\s*[:：]\s*/gi, '')
      .replace(/^(?:⚠️\s*)?(?:فرق\s*المعنى|تنبيه\s*المعنى|تنبيه|ملاحظة)\s*[:：]\s*/gi, '')
      .trim();
  }

  function renderUsageMetaHTML(meta) {
    if (!meta || typeof meta !== 'object') return '';
    const freqMap = {
      daily: { label: '🟢 يومي شائع', cls: 'usage-freq-daily' },
      medium: { label: '🔵 متداول', cls: 'usage-freq-medium' },
      rare: { label: '🟣 نادر / رسمي', cls: 'usage-freq-rare' },
    };
    const ctxMap = {
      street: '🗣️ شارع / محادثة',
      work: '💼 عمل / رسمي',
      news_politics: '📰 أخبار / سياسة',
      literary: '📖 أدبي / مكتوب',
      technical: '⚙️ تقني / متخصص',
    };
    const posArMap = {
      noun: 'اسم',
      verb: 'فعل',
      adjective: 'صفة',
      phrase: 'تعبير',
    };
    const freq = freqMap[meta.frequency] || freqMap.medium;
    const ctxLabel = ctxMap[meta.context] || ctxMap.work;
    const altClean = String(meta.street_alternative || '').trim();
    let streetBoxHtml = '';
    if (altClean && meta.street_mode !== 'original_is_natural') {
      const mode = meta.street_mode === 'both_fine'
        ? 'both_fine'
        : (meta.street_mode === 'street_preferred'
          ? 'street_preferred'
          : (meta.street_usage_pct && meta.street_usage_pct < 70 ? 'both_fine' : 'street_preferred'));
      const modeCls = mode === 'both_fine' ? 'mode-both' : 'mode-preferred';
      const pctPart = typeof meta.street_usage_pct === 'number' && meta.street_usage_pct > 0
        ? ` (~${meta.street_usage_pct}%)`
        : '';
      const modeTitle = mode === 'both_fine'
        ? `⚖️ الاتنين شغالين${pctPart}`
        : `🗣️ في الشارع أكتر${pctPart}`;
      const posHtml = meta.street_alt_pos && posArMap[meta.street_alt_pos]
        ? `<span class="usage-pos-badge">${posArMap[meta.street_alt_pos]}</span>`
        : '';
      const shiftHtml = meta.pos_shift_note_ar
        ? `<span class="usage-pos-shift-inline">${formatMixedArabicHTML(meta.pos_shift_note_ar)}</span>`
        : '';
      const meaningHtml = meta.street_alt_meaning_ar
        ? `<span class="usage-alt-meaning">— ${formatMixedArabicHTML(meta.street_alt_meaning_ar)}</span>`
        : '';
      const prepPrefix = meta.street_alt_preposition ? '🔗 حرف الجر: ' : '📌 ';
      const grammarHtml = meta.street_alt_grammar
        ? `<span class="usage-alt-grammar">${prepPrefix}${formatMixedArabicHTML(meta.street_alt_grammar)}</span>`
        : (meta.street_alt_preposition
          ? `<span class="usage-alt-grammar">🔗 حرف الجر: <bdi class="bidi-de" dir="ltr">${escapeHtml(meta.street_alt_preposition)}</bdi></span>`
          : '');
      const wvs = meta.work_vs_street && typeof meta.work_vs_street === 'object' ? meta.work_vs_street : null;
      const workUseText = (wvs && wvs.work_use_ar) || meta.original_situation_ar || '';
      const streetUseText = (wvs && wvs.street_use_ar) || meta.street_situation_ar || '';
      const workUseHtml = workUseText
        ? `<div><span class="usage-work-label">💼 العمل:</span> ${formatMixedArabicHTML(workUseText)}</div>`
        : '';
      const streetUseHtml = streetUseText
        ? `<div><span class="usage-sit-label">🗣️ الشارع:</span> ${formatMixedArabicHTML(streetUseText)}</div>`
        : '';
      const cleanedWarn = stripLeadingWarningPrefix(meta.meaning_scope_warning_ar);
      const scopeWarnHtml = cleanedWarn
        ? `<div class="usage-scope-warn">⚠️ <span class="usage-scope-warn-label">فرق المعنى:</span> ${formatMixedArabicHTML(cleanedWarn)}</div>`
        : '';
      const whySitBlock = (workUseHtml || streetUseHtml || scopeWarnHtml)
        ? `<div class="usage-street-why-sit">${workUseHtml}${streetUseHtml}${scopeWarnHtml}</div>`
        : '';
      const exDe = String(meta.street_example || '').trim();
      const exAr = String(meta.street_example_ar || '').trim();
      const exHtml = exDe
        ? `<div class="usage-street-ex-row"><div class="usage-street-ex-top"><button type="button" class="usage-street-ex-speak" data-speak-alt="${escapeHtml(cleanSpokenStreetAlt(exDe))}" title="استمع للمثال">🔊</button><span class="usage-street-ex-de de-text" dir="ltr">${highlightStarterTargetHTML(exDe, altClean)}</span></div>${exAr ? `<div class="usage-street-ex-ar">${formatMixedArabicHTML(exAr)}</div>` : ''}</div>`
        : '';
      streetBoxHtml = `
        <div class="usage-street-box ${modeCls}">
          <div class="usage-street-head">
            <span class="usage-street-title">${modeTitle}</span>
            ${posHtml}
            ${shiftHtml}
          </div>
          <div class="usage-street-head">
            <button type="button" class="usage-street-alt-btn" data-speak-alt="${escapeHtml(cleanSpokenStreetAlt(altClean))}" title="اضغط للاستماع"><span class="de-text" dir="ltr">${escapeHtml(altClean)}</span> <span>🔊</span></button>
            ${meaningHtml}
            ${grammarHtml}
          </div>
          ${whySitBlock}
          ${exHtml}
        </div>
      `;
    }
    const noteHtml = (!streetBoxHtml && meta.spoken_note)
      ? `<span class="usage-note-text">• ${formatMixedArabicHTML(meta.spoken_note)}</span>`
      : '';

    const headPctLabel = typeof meta.headword_usage_pct === 'number' && meta.headword_usage_pct > 0
      ? ` ~${meta.headword_usage_pct}%`
      : '';

    return `
      <div class="usage-badges-row">
        <span class="usage-badge ${freq.cls}">${freq.label}${headPctLabel}</span>
        <span class="usage-badge usage-ctx-badge">${ctxLabel}</span>
        ${noteHtml}
        ${streetBoxHtml}
      </div>
    `;
  }

  function highlightPrepInSentenceHTML(sentence, prep) {
    const safe = escapeHtml(sentence || '');
    const p = String(prep || '').trim();
    if (!safe || !p) return safe;
    const escP = p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const rx = new RegExp(`(^|\\s)(${escP})(?=\\s|$|[.,!?;:])`, 'i');
    return safe.replace(rx, '$1<span class="prep-key-hl">$2</span>');
  }

  function renderDeepExplainBodyHTML(deep, opts = {}) {
    if (!deep || typeof deep !== 'object') return '';
    const meaningsHtml = (deep.meanings || []).map((m) => `
      <div class="deep-explain-meaning-card">
        ${m.title_ar ? `<div style="font-weight:800; color:#4C1D95;">${escapeHtml(m.title_ar)}</div>` : ''}
        ${m.pattern ? `<div><span class="prep-formula-pill de-text" dir="ltr">${escapeHtml(m.pattern)}</span></div>` : ''}
        ${m.example_de ? `
          <div class="prep-ex-wrap">
            <div class="prep-ex-row">
              <span class="prep-ex-text de-text" dir="ltr">${escapeHtml(m.example_de)}</span>
              <button type="button" class="prep-mini-ex-btn" data-speak-prep-ex="${escapeHtml(m.example_de)}" title="استمع للمثال">🔊</button>
            </div>
            ${m.example_ar ? `<div class="prep-ex-ar">${escapeHtml(m.example_ar)}</div>` : ''}
          </div>
        ` : ''}
      </div>
    `).join('');

    const mp = deep.mistake_pair && typeof deep.mistake_pair === 'object' ? deep.mistake_pair : null;
    const trapHtml = (mp && (mp.wrong_de || mp.correct_de || mp.reason_ar))
      ? `<div class="deep-explain-trap">
           <div class="deep-explain-sec-title" style="color:#9A3412;">2. فخ الترجمة الحرفية</div>
           ${mp.wrong_de ? `<div>❌ <span style="font-weight:800;">خطأ شائع:</span> <span class="de-text" dir="ltr">${escapeHtml(mp.wrong_de)}</span></div>` : ''}
           ${mp.reason_ar ? `<div style="font-size:0.73rem; font-weight:600;">${escapeHtml(mp.reason_ar)}</div>` : ''}
           ${mp.correct_de ? `
             <div class="prep-ex-row" style="margin-top:2px;">
               <span>✅ <span style="font-weight:800;">الصح:</span></span>
               <span class="prep-ex-text de-text" dir="ltr">${escapeHtml(mp.correct_de)}</span>
               <button type="button" class="prep-mini-ex-btn" data-speak-prep-ex="${escapeHtml(mp.correct_de)}" title="استمع للصحيح">🔊</button>
             </div>
           ` : ''}
         </div>`
      : (deep.common_mistake_ar
          ? `<div class="deep-explain-trap">
               <div class="deep-explain-sec-title" style="color:#9A3412;">2. فخ الترجمة الحرفية</div>
               <div>⚠️ ${escapeHtml(deep.common_mistake_ar)}</div>
             </div>`
          : '');

    const extraList = Array.isArray(deep.extra_examples) ? deep.extra_examples.filter((x) => x && x.de) : [];
    const extraHtml = extraList.length > 0
      ? `<div>
           <div class="deep-explain-sec-title">3. مثالان إضافيان من الحياة اليومية</div>
           ${extraList.slice(0, 2).map((ex) => `
             <div class="prep-ex-wrap" style="margin-top:4px;">
               <div class="prep-ex-row">
                 <span class="prep-ex-text de-text" dir="ltr">${escapeHtml(ex.de)}</span>
                 <button type="button" class="prep-mini-ex-btn" data-speak-prep-ex="${escapeHtml(ex.de)}" title="استمع للمثال">🔊</button>
               </div>
               ${ex.ar ? `<div class="prep-ex-ar">${escapeHtml(ex.ar)}</div>` : ''}
             </div>
           `).join('')}
         </div>`
      : '';

    const ctxAttr = escapeHtml(opts.contextText || '');
    const askHtml = `
      <div>
        <div class="deep-explain-sec-title">4. اسألني لو لسه في نقطة مش واضحة</div>
        <form class="deep-ask-form" data-deep-ask-ctx="${ctxAttr}">
          <input type="text" class="deep-ask-input" placeholder="اكتب سؤالك هنا عن استخدام الكلمة أو حرف الجر..." />
          <button type="submit" class="deep-ask-btn">اسأل</button>
        </form>
        <div class="deep-ask-answer"></div>
      </div>
    `;

    return `
      <div class="deep-explain-sec-title">1. التركيب والفرق ببساطة</div>
      ${deep.summary_ar ? `<div class="deep-explain-summary">${escapeHtml(deep.summary_ar)}</div>` : ''}
      ${meaningsHtml}
      ${deep.reflexive_note_ar ? `<div class="prep-pattern-tip">🔄 ${escapeHtml(deep.reflexive_note_ar)}</div>` : ''}
      ${trapHtml}
      ${extraHtml}
      ${askHtml}
    `;
  }

  function renderPrepositionMetaHTML(meta, opts = {}) {
    if (!meta || typeof meta !== 'object') return '';
    const hasPrep = Boolean(meta.has_preposition && Array.isArray(meta.items) && meta.items.length > 0);
    const mode = meta.usage_mode || (hasPrep ? 'required_prep' : 'direct_only');
    if (mode === 'direct_only' || !hasPrep) return '';

    const modeMeta = mode === 'required_prep'
      ? { boxCls: 'prep-mode-required', badgeCls: 'prep-mode-badge-required', label: '⚠️ يحتاج حرف جر ثابت' }
      : { boxCls: 'prep-mode-hybrid', badgeCls: 'prep-mode-badge-hybrid', label: '🔗 حرف جر شائع' };

    const reflBadge = meta.is_reflexive ? `<span class="prep-refl-badge">🔄 انعكاسي (sich)</span>` : '';

    const itemsHtml = meta.items.map((it) => {
      const cShort = (it.case_short || '').trim() || (it.case === 'Dativ' ? '+D' : (it.case === 'Genitiv' ? '+G' : '+A'));
      const cClass = cShort === '+D' ? 'prep-case-dat' : (cShort === '+G' ? 'prep-case-gen' : 'prep-case-akk');
      const formulaHtml = it.formula && it.formula !== `${it.preposition} (${cShort})`
        ? `<span class="prep-formula-pill de-text" dir="ltr">${escapeHtml(it.formula)}</span>`
        : '';
      const exHtml = it.mini_example
        ? `<div class="prep-ex-wrap">
             <div class="prep-ex-row">
               <span class="prep-ex-text de-text" dir="ltr">${highlightPrepInSentenceHTML(it.mini_example, it.preposition)}</span>
               <button type="button" class="prep-mini-ex-btn" data-speak-prep-ex="${escapeHtml(it.mini_example)}" title="استمع للمثال">🔊</button>
             </div>
             ${it.mini_example_ar ? `<div class="prep-ex-ar">${escapeHtml(it.mini_example_ar)}</div>` : ''}
           </div>`
        : '';
      return `
        <div class="prep-item-row">
          <span class="prep-pill ${cClass}" dir="ltr">${escapeHtml(it.preposition)} (${escapeHtml(cShort)})</span>
          ${formulaHtml}
          ${it.when_ar ? `<span class="prep-when-ar">${escapeHtml(it.when_ar)}</span>` : ''}
          ${exHtml}
        </div>
      `;
    }).join('');

    const tipHtml = meta.pattern_tip_ar
      ? `<div class="prep-pattern-tip">${formatMixedArabicHTML(meta.pattern_tip_ar)}</div>`
      : '';

    const clipId = opts.clipId;
    const deepCached = opts.deepExplain;
    const contextText = opts.contextText || meta.direct_pattern || '';
    const deeperBtnHtml = clipId
      ? `<div class="prep-footer-bar">
           <button type="button" class="btn-explain-deeper" data-explain-clip="${clipId}">
             <span>🧠</span><span>فهمني أكتر${deepCached ? ' ✓' : ''}</span>
           </button>
         </div>
         <div class="deep-explain-drawer${opts.isDeepOpen ? ' open' : ''}" data-deep-clip-box="${clipId}">
           ${deepCached ? renderDeepExplainBodyHTML(deepCached, { contextText }) : ''}
         </div>`
      : '';

    return `
      <div class="prep-guide-box ${modeMeta.boxCls}">
        <div class="prep-mode-top">
          <span class="prep-mode-badge ${modeMeta.badgeCls}">${modeMeta.label}</span>
          ${reflBadge}
        </div>
        <div class="prep-items-list">${itemsHtml}</div>
        ${tipHtml}
        ${deeperBtnHtml}
      </div>
    `;
  }

  function renderClips() {
    const items = state.clipsList || [];
    const totalCount = items.length;
    const specialCount = items.filter((c) => Boolean(c.is_special)).length;

    state.clipsCount = totalCount;
    clipsCountBadge.textContent = totalCount;
    if (clipsFilterAllCount) clipsFilterAllCount.textContent = totalCount;
    if (clipsFilterSpecialCount) clipsFilterSpecialCount.textContent = specialCount;

    if (clipsFilterAllBtn) clipsFilterAllBtn.classList.toggle('active', state.clipsFilter === 'all');
    if (clipsFilterSpecialBtn) clipsFilterSpecialBtn.classList.toggle('active', state.clipsFilter === 'special');

    const visibleItems = state.clipsFilter === 'special'
      ? items.filter((c) => Boolean(c.is_special))
      : items;

    if (visibleItems.length === 0) {
      if (state.clipsFilter === 'special' && totalCount > 0) {
        clipsListContainer.innerHTML = `<p style="color: #B45309; font-size: 0.9rem;">لا توجد كلمات في قائمة «مميز جداً» بعد. حدد أي كلمة واضغط "⭐ مميز جداً" أو اضغط النجمة ☆ بجانب أي عنصر.</p>`;
      } else {
        clipsListContainer.innerHTML = `<p style="color: #6D28D9; font-size: 0.9rem;">الحافظة فارغة حالياً. اضغط "حفظ بالحافظة" على أي جملة أو كلمة لحفظها هنا بشكل دائم.</p>`;
      }
      return;
    }

    clipsListContainer.innerHTML = '';
    visibleItems.forEach((clip) => {
      const isSpecial = Boolean(clip.is_special);
      const card = document.createElement('div');
      card.className = `clip-card${isSpecial ? ' clip-card-special' : ''}`;
      card.innerHTML = `
        <div class="clip-main-row">
          <div class="clip-texts">
            ${isSpecial ? `<span class="special-clip-badge" title="كلمة مميزة جداً للمراجعة اليومية">⭐ مميز جداً</span>` : ''}
            <span class="clip-de de-text">${renderTokenizedGermanWithGenders(clip.text)}</span>
            ${clip.surface_form && clip.surface_form.toLowerCase() !== String(clip.text || '').toLowerCase() ? `<span class="rep-category-badge" style="background:#F1F5F9; color:#475569;" dir="ltr">من النص: ${escapeHtml(clip.surface_form)}</span>` : ''}
            ${clip.arabic_meaning ? `<span class="clip-ar">— ${escapeHtml(clip.arabic_meaning)}</span>` : ''}
            ${clip.label ? `<span class="rep-category-badge" style="background:#EDE9FE; color:#5B21B6;">${escapeHtml(clip.label)}</span>` : ''}
          </div>
          <div class="clip-actions">
            <button type="button" class="btn-icon-sm btn-star-clip${isSpecial ? ' active' : ''}" title="${isSpecial ? 'إزالة من مميز جداً' : 'إضافة إلى مميز جداً'}">${isSpecial ? '⭐' : '☆'}</button>
            <button type="button" class="btn-icon-sm btn-speak-clip" title="استمع">🔊</button>
            <button type="button" class="btn-icon-sm btn-toggle-clip" title="عرض التفاصيل والأمثلة">▼</button>
            <button type="button" class="btn-icon-sm btn-explain-clip" title="توليد أمثلة وشرح جديد">✨</button>
            <button type="button" class="btn-icon-sm btn-copy-clip" title="نسخ">📋</button>
            <button type="button" class="btn-icon-sm btn-del-clip" title="حذف" style="color:#DC2626;">🗑️</button>
          </div>
        </div>
        ${(Array.isArray(clip.extra_meanings_ar) && clip.extra_meanings_ar.length > 0) ? `<div style="font-size:11.5px; color:#0F766E; font-weight:700; margin:2px 0 4px;" dir="rtl">معانٍ أخرى: ${clip.extra_meanings_ar.map(m => escapeHtml(m)).join(' • ')}</div>` : ''}
        ${(clip.text && clip.text.trim().split(/\s+/).length <= 4 && clip.usage_meta && clip.usage_meta.quick_example) ? `<div data-clip-starter-slot="${clip.id}">${renderStarterExampleHTML(clip)}</div>` : ''}
        ${renderUsageMetaHTML(clip.usage_meta)}
        ${renderPrepositionMetaHTML(clip.preposition_meta, { clipId: clip.id, deepExplain: clip.deep_explain, contextText: `${clip.text}${clip.arabic_meaning ? ' — ' + clip.arabic_meaning : ''}` })}
        <div class="clip-details-drawer ${clip.is_open ? 'open' : ''}">
          ${clip.grammar_explanation ? `<div style="font-weight:600; margin-bottom:6px;">📖 ${escapeHtml(clip.grammar_explanation)}</div>` : ''}
          ${renderClipSynonymsHTML(clip)}
          <div class="clip-examples-list">
            ${(clip.examples || [])
              .map((ex) => `<div class="rule-example-box"><span class="de-text" style="font-weight:600;">${escapeHtml(ex.de || ex)}</span> ${ex.ar ? `<span>— ${escapeHtml(ex.ar)}</span>` : ''}</div>`)
              .join('')}
          </div>
        </div>
      `;

      const drawer = card.querySelector('.clip-details-drawer');
      const bindClipSwapReset = () => {
        const starterSlot = card.querySelector(`[data-clip-starter-slot="${clip.id}"]`);
        if (!starterSlot) return;
        starterSlot.querySelectorAll('[data-speak-alt]').forEach((btn) => {
          btn.onclick = (ev) => {
            ev.stopPropagation();
            speakGerman(cleanSpokenStreetAlt(btn.getAttribute('data-speak-alt')));
          };
        });
        const rBtn = starterSlot.querySelector('[data-clip-reset]');
        if (rBtn) {
          rBtn.onclick = (ev) => {
            ev.stopPropagation();
            activeClipSwappedSyn.delete(clip.id);
            starterSlot.innerHTML = renderStarterExampleHTML(clip);
            bindClipSwapReset();
            card.querySelectorAll('[data-syn-swap-word]').forEach((b) => b.classList.remove('active'));
          };
        }
      };
      bindClipSwapReset();
      card.querySelectorAll('[data-speak-alt]').forEach((btn) => {
        btn.onclick = (e) => {
          e.stopPropagation();
          speakGerman(cleanSpokenStreetAlt(btn.getAttribute('data-speak-alt')));
        };
      });
      card.querySelectorAll('.prep-mini-ex-btn').forEach((btn) => {
        btn.onclick = (e) => {
          e.stopPropagation();
          speakGerman(btn.getAttribute('data-speak-prep-ex'));
        };
      });
      card.querySelectorAll('[data-speak-clip-syn]').forEach((btn) => {
        btn.onclick = (e) => {
          e.stopPropagation();
          speakGerman(btn.getAttribute('data-speak-clip-syn'));
        };
      });
      card.querySelectorAll('[data-syn-swap-word]').forEach((btn) => {
        btn.onclick = (e) => {
          e.stopPropagation();
          const synWord = btn.getAttribute('data-syn-swap-word') || '';
          const swapMode = btn.getAttribute('data-syn-swap-mode') || 'swap';
          const swappedDe = btn.getAttribute('data-swapped-de') || '';
          const swappedAr = btn.getAttribute('data-swapped-ar') || '';
          if (!synWord || !swappedDe) return;
          const starterSlot = card.querySelector(`[data-clip-starter-slot="${clip.id}"]`);
          const cur = activeClipSwappedSyn.get(clip.id);
          const isSame = Boolean(cur && cur.synWord.toLowerCase() === synWord.toLowerCase());
          card.querySelectorAll('[data-syn-swap-word]').forEach((b) => b.classList.remove('active'));
          if (starterSlot) {
            if (isSame) {
              activeClipSwappedSyn.delete(clip.id);
            } else {
              activeClipSwappedSyn.set(clip.id, { synWord, swappedDe, swappedAr, mode: swapMode });
              btn.classList.add('active');
            }
            starterSlot.innerHTML = renderStarterExampleHTML(clip);
            bindClipSwapReset();
            return;
          }
          const preview = card.querySelector('.syn-clip-swap-preview');
          if (preview) {
            const samePrev = preview.classList.contains('open') && preview.getAttribute('data-active-syn') === synWord;
            if (samePrev) {
              preview.classList.remove('open');
              preview.removeAttribute('data-active-syn');
              preview.innerHTML = '';
            } else {
              const isOwnMode = swapMode === 'own';
              btn.classList.add('active');
              preview.setAttribute('data-active-syn', synWord);
              preview.innerHTML = `
                <div class="starter-swap-bar"${isOwnMode ? ' style="color:#92400e;"' : ''}>
                  <span>${isOwnMode ? '⚠️ مثال لسياق مختلف:' : '🔁 بالمرادف:'} <bdi class="bidi-de de-text" dir="ltr">${escapeHtml(synWord)}</bdi></span>
                  <button type="button" class="starter-reset-btn" data-close-clip-swap="1">↩️ إغلاق</button>
                </div>
                <div class="starter-ex-de-row">
                  <button type="button" class="starter-ex-speak" data-speak-alt="${escapeHtml(cleanSpokenStreetAlt(swappedDe))}" title="استمع">🔊</button>
                  <span class="starter-ex-de de-text" dir="ltr">${highlightStarterTargetHTML(swappedDe, synWord)}</span>
                </div>
                ${swappedAr ? `<div class="starter-ex-ar">${formatMixedArabicHTML(swappedAr)}</div>` : ''}
              `;
              preview.classList.add('open');
              preview.querySelectorAll('[data-speak-alt]').forEach((sb) => {
                sb.onclick = (ev) => { ev.stopPropagation(); speakGerman(cleanSpokenStreetAlt(sb.getAttribute('data-speak-alt'))); };
              });
              const closeBtn = preview.querySelector('[data-close-clip-swap]');
              if (closeBtn) {
                closeBtn.onclick = (ev) => {
                  ev.stopPropagation();
                  preview.classList.remove('open');
                  preview.removeAttribute('data-active-syn');
                  preview.innerHTML = '';
                  card.querySelectorAll('[data-syn-swap-word]').forEach((b) => b.classList.remove('active'));
                };
              }
            }
          }
        };
      });
      card.querySelectorAll('[data-syn-diff]').forEach((btn) => {
        btn.onclick = (e) => {
          e.stopPropagation();
          const wrap = btn.closest('.clip-details-drawer');
          const box = wrap ? wrap.querySelector('.syn-diff-popover') : null;
          if (!box) return;
          const synWord = btn.getAttribute('data-syn-word') || '';
          const diffText = btn.getAttribute('data-syn-diff') || '';
          const isSameOpen = box.classList.contains('open') && box.getAttribute('data-active-syn') === synWord;
          card.querySelectorAll('.syn-diff-btn').forEach((b) => b.classList.remove('active'));
          if (isSameOpen) {
            box.classList.remove('open');
            box.removeAttribute('data-active-syn');
          } else {
            btn.classList.add('active');
            box.setAttribute('data-active-syn', synWord);
            box.innerHTML = `<bdi class="bidi-de" dir="ltr">${escapeHtml(synWord)}</bdi>: ${formatMixedArabicHTML(diffText)}`;
            box.classList.add('open');
          }
        };
      });
      const deeperBtn = card.querySelector('.btn-explain-deeper');
      if (deeperBtn) {
        deeperBtn.onclick = async (e) => {
          e.stopPropagation();
          const box = card.querySelector(`[data-deep-clip-box="${clip.id}"]`);
          if (!box) return;
          if (box.classList.contains('open')) {
            box.classList.remove('open');
            return;
          }
          const clipCtx = `${clip.text}${clip.arabic_meaning ? ' — ' + clip.arabic_meaning : ''}`;
          if (clip.deep_explain && clip.deep_explain.summary_ar) {
            box.innerHTML = renderDeepExplainBodyHTML(clip.deep_explain, { contextText: clipCtx });
            box.querySelectorAll('.prep-mini-ex-btn').forEach((b) => {
              b.onclick = (ev) => { ev.stopPropagation(); speakGerman(b.getAttribute('data-speak-prep-ex')); };
            });
            box.classList.add('open');
            return;
          }
          deeperBtn.disabled = true;
          deeperBtn.innerHTML = '<span>⏳</span><span>جاري الشرح...</span>';
          try {
            const res = await fetch(`/api/clips/${clip.id}/explain-deeper`, { method: 'POST' });
            if (res.ok) {
              const data = await res.json();
              clip.deep_explain = data.deep_explain;
              deeperBtn.innerHTML = '<span>🧠</span><span>فهمني أكتر ✓</span>';
              box.innerHTML = renderDeepExplainBodyHTML(clip.deep_explain, { contextText: clipCtx });
              box.querySelectorAll('.prep-mini-ex-btn').forEach((b) => {
                b.onclick = (ev) => { ev.stopPropagation(); speakGerman(b.getAttribute('data-speak-prep-ex')); };
              });
              box.classList.add('open');
            } else {
              deeperBtn.innerHTML = '<span>🧠</span><span>فهمني أكتر</span>';
              showToast('تعذر تحميل الشرح العميق حالياً.', 2200);
            }
          } catch (_) {
            deeperBtn.innerHTML = '<span>🧠</span><span>فهمني أكتر</span>';
          } finally {
            deeperBtn.disabled = false;
          }
        };
      }
      card.querySelector('.btn-star-clip').onclick = async () => {
        const nextState = !isSpecial;
        const patchRes = await fetch(`/api/clips/${clip.id}/special`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ is_special: nextState }),
        });
        if (patchRes.ok) {
          await loadClips();
          broadcastClipsUpdate();
          showToast(nextState ? `⭐ تمت إضافة "${clip.text}" إلى «مميز جداً».` : `تمت إزالة "${clip.text}" من «مميز جداً».`, 2000);
        }
      };
      card.querySelector('.btn-speak-clip').onclick = () => speakGerman(clip.text);
      card.querySelector('.btn-copy-clip').onclick = () => copyToClipboard(clip.text);
      card.querySelector('.btn-toggle-clip').onclick = () => drawer.classList.toggle('open');
      card.querySelector('.btn-del-clip').onclick = async () => {
        await fetch(`/api/clips/${clip.id}`, { method: 'DELETE' });
        await loadClips();
        broadcastClipsUpdate();
        showToast('تم حذف العنصر من الحافظة.', 1800);
      };
      card.querySelector('.btn-explain-clip').onclick = async () => {
        showToast('جاري توليد شرح وأمثلة سياقية بالذكاء الاصطناعي... ⏳', 3000);
        const expRes = await fetch(`/api/clips/${clip.id}/explain`, { method: 'POST' });
        if (expRes.ok) {
          await loadClips();
          broadcastClipsUpdate();
          showToast('✅ تم تحديث الشرح والأمثلة بنجاح!', 2000);
        }
      };

      clipsListContainer.appendChild(card);
    });
  }

  async function submitDeepAskCoach(form, qOverride) {
    const input = form.querySelector('.deep-ask-input');
    const ansBox = form.parentElement ? form.parentElement.querySelector('.deep-ask-answer') : null;
    const q = String(typeof qOverride === 'string' ? qOverride : (input && input.value ? input.value : '')).trim();
    if (!q || !ansBox) return;
    const ctx = form.getAttribute('data-deep-ask-ctx') || '';
    const btn = form.querySelector('.deep-ask-btn');
    if (btn) btn.disabled = true;
    ansBox.classList.add('open');
    ansBox.innerHTML = '<span>⏳ جاري الإجابة...</span>';
    beginLiveInteractive();
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, current_sentence: ctx }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        const cleanMsg = formatCleanAssistantError(res.status, errBody.detail || errBody.error || '');
        ansBox.innerHTML = `<div style="color:#92400E; font-weight:700;">${escapeHtml(cleanMsg)}</div><button type="button" class="assistant-retry-btn" data-retry-deep-coach="1">🔄 إعادة المحاولة</button>`;
        const rBtn = ansBox.querySelector('[data-retry-deep-coach]');
        if (rBtn) rBtn.onclick = () => submitDeepAskCoach(form, q);
        return;
      }
      const data = await res.json();
      let html = `<div>${escapeHtml(data.answer_ar || '')}</div>`;
      if (data.german_highlight) {
        html += `<div class="de-text" dir="ltr" style="margin-top:4px; font-weight:700; color:#4C1D95;">✨ ${escapeHtml(data.german_highlight)}</div>`;
      }
      ansBox.innerHTML = html;
      if (input) input.value = '';
    } catch (err) {
      const cleanMsg = formatCleanAssistantError(0, err && err.message ? err.message : '');
      ansBox.innerHTML = `<div style="color:#92400E; font-weight:700;">${escapeHtml(cleanMsg)}</div><button type="button" class="assistant-retry-btn" data-retry-deep-coach="1">🔄 إعادة المحاولة</button>`;
      const rBtn = ansBox.querySelector('[data-retry-deep-coach]');
      if (rBtn) rBtn.onclick = () => submitDeepAskCoach(form, q);
    } finally {
      endLiveInteractive();
      if (btn) btn.disabled = false;
    }
  }

  document.addEventListener('submit', async (ev) => {
    const form = ev.target && ev.target.closest ? ev.target.closest('.deep-ask-form') : null;
    if (!form) return;
    ev.preventDefault();
    ev.stopPropagation();
    await submitDeepAskCoach(form);
  });

  let isEnrichingClipUsage = false;
  let isEnrichingClipPreps = false;
  let isEnrichingClipSyns = false;

  async function enrichMissingClipsOnDemand() {
    if (isLiveInteractiveBusy()) return;
    const btn = document.getElementById('btn-enrich-clips');
    if (btn) {
      btn.disabled = true;
      btn.textContent = '⏳ جاري التحليل...';
    }
    try {
      const hasMissingUsage = state.clipsList.some((c) => !isUsageMetaV6Complete(c.usage_meta));
      if (hasMissingUsage && !isEnrichingClipUsage) {
        isEnrichingClipUsage = true;
        try {
          const r = await fetch('/api/clips/enrich-usage', { method: 'POST' });
          const enriched = r.ok ? await r.json() : null;
          if (enriched && Array.isArray(enriched.items)) {
            state.clipsList = enriched.items;
            renderClips();
          }
        } finally {
          isEnrichingClipUsage = false;
        }
      }

      const hasMissingPreps = state.clipsList.some((c) => !c.preposition_meta || c.preposition_meta.schema_version !== 3);
      if (hasMissingPreps && !isEnrichingClipPreps) {
        isEnrichingClipPreps = true;
        try {
          const r = await fetch('/api/clips/enrich-prepositions', { method: 'POST' });
          const enriched = r.ok ? await r.json() : null;
          if (enriched && Array.isArray(enriched.items)) {
            state.clipsList = enriched.items;
            renderClips();
          }
        } finally {
          isEnrichingClipPreps = false;
        }
      }

      const hasMissingSyns = state.clipsList.some((c) => (c.synonyms || []).length > 0 && isUsageMetaV6Complete(c.usage_meta) && !isSynonymMetaComplete(c));
      if (hasMissingSyns && !isEnrichingClipSyns) {
        isEnrichingClipSyns = true;
        try {
          const r = await fetch('/api/clips/enrich-synonyms', { method: 'POST' });
          const enriched = r.ok ? await r.json() : null;
          if (enriched && Array.isArray(enriched.items)) {
            state.clipsList = enriched.items;
            renderClips();
          }
        } finally {
          isEnrichingClipSyns = false;
        }
      }
      showToast('✨ تم تحديث تحليل عناصر الحافظة.', 2500);
    } catch (e) {
      console.warn('On-demand clip enrich error:', e);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '✨ تحليل الحافظة بالذكاء الاصطناعي';
      }
    }
  }

  const btnEnrichClips = document.getElementById('btn-enrich-clips');
  if (btnEnrichClips) {
    btnEnrichClips.addEventListener('click', enrichMissingClipsOnDemand);
  }

  async function loadClips() {
    try {
      const res = await fetch('/api/clips');
      if (!res.ok) return;
      const data = await res.json();
      state.clipsList = data.items || [];
      renderClips();
    } catch (e) {
      console.warn('Failed to load clips:', e);
    }
  }

  async function saveClipDirect(text, arabicMeaning = '', label = '', isSpecial = false) {
    if (!text || !text.trim()) return;
    try {
      if (!arabicMeaning) {
        showToast(isSpecial ? 'جاري إضافة وترجمة الكلمة إلى «مميز جداً»... ⏳' : 'جاري حفظ وترجمة التعبير بالذكاء الاصطناعي... ⏳', 3500);
      }
      const res = await fetch('/api/clips', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: text.trim(),
          arabic_meaning: arabicMeaning,
          label: label,
          is_special: Boolean(isSpecial),
        }),
      });
      if (res.ok) {
        const savedClip = await res.json();
        await loadClips();
        broadcastClipsUpdate();
        if (isSpecial) {
          if (savedClip.upgraded_to_special) {
            showToast(`⭐ تمت ترقية "${savedClip.text}" إلى «مميز جداً» بنجاح!`, 2500);
          } else if (savedClip.already_existed && savedClip.was_special) {
            showToast(`⭐ "${savedClip.text}" موجود بالفعل في «مميز جداً»!`, 2200);
          } else {
            showToast(`⭐ تمت الإضافة إلى «مميز جداً»${savedClip.arabic_meaning ? `: ${savedClip.arabic_meaning}` : ''}!`, 2600);
          }
        } else if (savedClip.already_existed && savedClip.was_special) {
          showToast(`⭐ "${savedClip.text}" محفوظ بالفعل ضمن «مميز جداً»!`, 2200);
        } else if (savedClip.already_existed) {
          showToast(`📌 "${savedClip.text}" محفوظ بالفعل في الحافظة.`, 2000);
        } else if (savedClip.arabic_meaning) {
          showToast(`📌 تم حفظ وترجمة "${savedClip.text}" بنجاح!`, 2500);
        } else {
          showToast('📌 تم حفظ التعبير في الحافظة الدائمة.', 2000);
        }
      } else {
        const err = await res.json().catch(() => ({}));
        showToast(`تعذر حفظ التعبير: ${err.detail || res.statusText}`, 3000);
      }
    } catch (e) {
      showToast('تعذر حفظ التعبير.', 2000);
    }
  }

  // ============================================================================
  // Native Client-Side Word (.docx) Document Generator (Pure JS + JSZip)
  // ============================================================================
  async function generateAndDownloadDocx() {
    showToast('جاري إنشاء ملف Word (.docx)... ⏳', 2500);

    // Fetch latest clips & turns from SQLite
    let clips = [];
    let turns = [];
    try {
      const [resClips, resTurns] = await Promise.all([fetch('/api/clips'), fetch('/api/turns')]);
      clips = (await resClips.json()).items || [];
      turns = (await resTurns.json()).items || [];
    } catch (e) {
      console.warn('Failed to fetch data for export:', e);
    }

    if (clips.length === 0 && turns.length === 0) {
      showToast('⚠️ لا توجد كلمات أو محادثات لتصديرها بعد.', 2500);
      return;
    }

    // Check if JSZip is available
    if (typeof JSZip !== 'undefined') {
      try {
        const zip = new JSZip();

        // 1. [Content_Types].xml
        zip.file(
          '[Content_Types].xml',
          `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>`
        );

        // 2. _rels/.rels
        zip.file(
          '_rels/.rels',
          `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>`
        );

        // 3. word/_rels/document.xml.rels
        zip.file(
          'word/_rels/document.xml.rels',
          `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>`
        );

        // 4. word/styles.xml
        zip.file(
          'word/styles.xml',
          `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Traditional Arabic"/>
        <w:sz w:val="24"/>
      </w:rPr>
    </w:rPrDefault>
  </w:docDefaults>
</w:styles>`
        );

        // 5. word/document.xml
        let paragraphsXml = `
          <w:p>
            <w:pPr><w:jc w:val="center"/></w:pPr>
            <w:r><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1E3A8A"/></w:rPr><w:t>German Coach 🇩🇪</w:t></w:r>
          </w:p>
          <w:p>
            <w:pPr><w:jc w:val="center"/></w:pPr>
            <w:r><w:rPr><w:sz w:val="24"/><w:color w:val="4B5563"/></w:rPr><w:t>الحافظة الذكية والمحادثات الألمانية المصححة (${state.level})</w:t></w:r>
          </w:p>
          <w:p><w:r><w:t></w:t></w:r></w:p>
        `;

        // Section: Clips
        if (clips.length > 0) {
          paragraphsXml += `
            <w:p>
              <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="5B21B6"/></w:rPr><w:t>📌 الحافظة الدائمة (${clips.length} تعبير):</w:t></w:r>
            </w:p>
          `;

          clips.forEach((c, idx) => {
            const german = escapeHtml(c.text);
            const arabic = escapeHtml(c.arabic_meaning || '');
            const explanation = escapeHtml(c.grammar_explanation || '');
            const examples = (c.examples || []).map((e) => `• ${escapeHtml(e.de || e)} (${escapeHtml(e.ar || '')})`).join(' | ');

            paragraphsXml += `
              <w:p>
                <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="065F46"/></w:rPr><w:t>${idx + 1}. ${german}</w:t></w:r>
                <w:r><w:rPr><w:sz w:val="24"/><w:color w:val="1E293B"/></w:rPr><w:t> ➔ ${arabic}</w:t></w:r>
              </w:p>
            `;
            if (explanation) {
              paragraphsXml += `<w:p><w:pPr><w:ind w:left="400"/></w:pPr><w:r><w:rPr><w:i/><w:sz w:val="20"/><w:color w:val="6B7280"/></w:rPr><w:t>الشرح: ${explanation}</w:t></w:r></w:p>`;
            }
            if (examples) {
              paragraphsXml += `<w:p><w:pPr><w:ind w:left="400"/></w:pPr><w:r><w:rPr><w:sz w:val="20"/><w:color w:val="374151"/></w:rPr><w:t>أمثلة: ${examples}</w:t></w:r></w:p>`;
            }
          });
        }

        // Section: Turns
        if (turns.length > 0) {
          paragraphsXml += `
            <w:p><w:r><w:t></w:t></w:r></w:p>
            <w:p>
              <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="065F46"/></w:rPr><w:t>💬 سجل المحادثات (${turns.length} جملة):</w:t></w:r>
            </w:p>
          `;

          turns.forEach((t, idx) => {
            const de = escapeHtml(t.corrected_german);
            const ar = escapeHtml(t.arabic_meaning || '');
            paragraphsXml += `
              <w:p>
                <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="0F766E"/></w:rPr><w:t>${idx + 1}. ${de}</w:t></w:r>
                ${ar ? `<w:r><w:rPr><w:sz w:val="24"/><w:color w:val="334155"/></w:rPr><w:t> (${ar})</w:t></w:r>` : ''}
              </w:p>
            `;
          });
        }

        const documentXml = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    ${paragraphsXml}
  </w:body>
</w:document>`;

        zip.file('word/document.xml', documentXml);

        const blob = await zip.generateAsync({
          type: 'blob',
          mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        });

        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `German_Coach_Vocabulary_${new Date().toISOString().slice(0, 10)}.docx`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);

        showToast('✅ تم تحميل ملف Word (.docx) بنجاح!', 3500);
        return;
      } catch (err) {
        console.warn('JSZip failed, falling back to Word HTML .doc:', err);
      }
    }

    // Fallback: Word-compatible HTML format
    downloadHtmlWordFallback(clips, turns);
  }

  function downloadHtmlWordFallback(clips, turns) {
    let content = `
      <html xmlns:o='urn:schemas-microsoft-com:office:office' xmlns:w='urn:schemas-microsoft-com:office:word' xmlns='http://www.w3.org/TR/REC-html40'>
      <head><meta charset='utf-8'><title>German Coach</title></head>
      <body style="font-family: Arial, sans-serif; direction: rtl; text-align: right;">
        <h1 style="color:#1E3A8A; text-align:center;">German Coach 🇩🇪</h1>
        <h3 style="color:#5B21B6;">الحافظة الذكية (${clips.length} تعبير):</h3>
        <ol>
          ${clips.map((c) => `<li><strong style="direction:ltr; display:inline-block;">${c.text}</strong> — ${c.arabic_meaning || ''}</li>`).join('')}
        </ol>
        <h3 style="color:#065F46;">سجل المحادثات (${turns.length} جملة):</h3>
        <ol>
          ${turns.map((t) => `<li><span style="direction:ltr; display:inline-block; font-weight:bold;">${t.corrected_german}</span> ${t.arabic_meaning ? `(${t.arabic_meaning})` : ''}</li>`).join('')}
        </ol>
      </body></html>
    `;
    const blob = new Blob([content], { type: 'application/msword;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `German_Coach_Vocabulary_${new Date().toISOString().slice(0, 10)}.doc`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast('✅ تم تحميل الملف بصيغة Word بنجاح.', 3000);
  }

  // ============================================================================
  // Telegram Backup
  // ============================================================================
  async function triggerTelegramBackup() {
    btnTelegramBackup.disabled = true;
    const orig = btnTelegramBackup.innerHTML;
    btnTelegramBackup.innerHTML = '<span>⏳</span><span>جاري النسخ...</span>';

    try {
      const res = await fetch('/api/backup/telegram', { method: 'POST' });
      const data = await res.json();
      if (res.ok && data.status === 'success') {
        showToast('✅ تم إرسال النسخة الاحتياطية لتليجرام بنجاح!', 4000);
      } else {
        const detail = data.detail || 'مفاتيح تليجرام غير مهيأة بعد في السيرفر.';
        showToast(`⚠️ تنبيه: ${detail}`, 5000);
      }
    } catch {
      showToast('❌ تعذر إجراء النسخ الاحتياطي.', 3500);
    } finally {
      btnTelegramBackup.disabled = false;
      btnTelegramBackup.innerHTML = orig;
    }
  }

  // ============================================================================
  // Event Listeners Binding
  // ============================================================================
  function setupEventListeners() {
    // Level selector
    levelSelect.addEventListener('change', (e) => {
      state.level = e.target.value;
      showToast(`تم ضبط المستوى المستهدف على ${state.level}`, 1500);
    });

    // Tone selector (Social Context)
    if (toneSelect) {
      toneSelect.value = state.tone;
      toneSelect.addEventListener('change', (e) => {
        state.tone = e.target.value;
        localStorage.setItem('coach_tone', state.tone);
        showToast(`تم ضبط السياق ونبرة الحديث على ${state.tone === 'Sie' ? 'رسمي (Sie)' : 'ودي (du)'}`, 1500);
      });
    }

    // Section 3 Triple Solution Tabs (⚡ Fast Stream Default + On-Demand Direct & Native)
    function switchSec3Tab(nextTab) {
      const normalized = ['fast', 'direct', 'native'].includes(nextTab) ? nextTab : 'fast';
      state.activeSec3Tab = normalized;
      try { localStorage.setItem('coach_sec3_tab', normalized); } catch (_) {}
      applySec3TabsUI();

      const activeText = (mainInput && mainInput.value.trim()) || state.lastSubmittedText || '';
      const targetKey = getSentenceKey(activeText, state.level, state.tone);

      if ((normalized === 'direct' || normalized === 'native') && activeText.length >= 3 && state.fullLoadedKey !== targetKey) {
        renderSection3();
        submitCorrection(false, false, normalized);
        return;
      }
      if (normalized === 'fast' && activeText.length >= 3 && (!state.fastResult || state.fastResult.key !== targetKey)) {
        renderSection3();
        submitCorrection(false, false, 'fast');
        return;
      }
      renderSection3();
    }

    if (tabBtnFast) tabBtnFast.addEventListener('click', () => switchSec3Tab('fast'));
    if (tabBtnDirect) tabBtnDirect.addEventListener('click', () => switchSec3Tab('direct'));
    if (tabBtnNative) tabBtnNative.addEventListener('click', () => switchSec3Tab('native'));

    // Section 4 Category Filter Chips
    if (sec4FilterChips && sec4FilterChips.length > 0) {
      sec4FilterChips.forEach((chip) => {
        chip.addEventListener('click', () => {
          sec4FilterChips.forEach((c) => c.classList.remove('active'));
          chip.classList.add('active');
          state.sec4Filter = chip.getAttribute('data-filter') || 'all';
          renderSection4();
        });
      });
    }

    // Input Mode Switcher (Correction vs Direct Translation Modes)
    if (modeTabCorrect) modeTabCorrect.addEventListener('click', () => setInputMode('correct'));
    if (modeTabDeAr) modeTabDeAr.addEventListener('click', () => setInputMode('de-ar'));
    if (modeTabArDe) modeTabArDe.addEventListener('click', () => setInputMode('ar-de'));

    // Direct Translation Card Actions (Audio, Copy, Pin Clip, Smart AI Bridge)
    if (btnDirectSpeak) {
      btnDirectSpeak.addEventListener('click', () => {
        const d = state.lastDirectTranslation;
        if (!d) return showToast('لا توجد ترجمة للاستماع بعد.', 1800);
        const germanSide = d.targetLang === 'de' ? d.translatedText : d.sourceText;
        if (germanSide) speakGerman(germanSide);
      });
    }
    if (btnDirectCopy) {
      btnDirectCopy.addEventListener('click', () => {
        const d = state.lastDirectTranslation;
        if (d && d.translatedText) copyToClipboard(d.translatedText, 'تم نسخ الترجمة الفورية 📋');
        else showToast('لا توجد ترجمة لنسخها.', 1800);
      });
    }
    if (btnDirectClip) {
      btnDirectClip.addEventListener('click', () => {
        const d = state.lastDirectTranslation;
        if (!d || !d.translatedText) return showToast('لا توجد ترجمة لحفظها.', 1800);
        const germanSide = d.targetLang === 'de' ? d.translatedText : d.sourceText;
        const arabicSide = d.targetLang === 'ar' ? d.translatedText : d.sourceText;
        saveClipDirect(germanSide, arabicSide, 'ترجمة فورية');
      });
    }
    if (btnDirectBridge) {
      btnDirectBridge.addEventListener('click', () => {
        const d = state.lastDirectTranslation;
        const curInput = mainInput ? mainInput.value.trim() : '';
        const textForAi = d
          ? (d.targetLang === 'de' && d.translatedText ? d.translatedText : d.sourceText)
          : curInput;
        if (!textForAi) return showToast('يرجى إدخال نص أو ترجمته أولاً.', 1800);
        state.inputMode = 'correct';
        try { localStorage.setItem('coach_input_mode', 'correct'); } catch (_) {}
        applyInputModeUI();
        if (mainInput) mainInput.value = textForAi;
        state.accumulatedSpeech = textForAi;
        state.lastSubmittedText = '';
        submitCorrection(false);
      });
    }

    // Mic Buttons
    btnMicDe.addEventListener('click', () => startRecording('de-DE'));
    btnMicAr.addEventListener('click', () => startRecording('ar-EG'));
    if (btnMicStop) {
      btnMicStop.addEventListener('click', () => {
        if (state.isRecording) {
          stopRecording();
          showToast('⏹️ تم إيقاف المايك بنجاح.', 2000);
        } else {
          showToast('ℹ️ المايك متوقف بالفعل.', 1800);
        }
      });
    }

    // Input actions
    btnClearInput.addEventListener('click', () => {
      resetConversationWorkspace({ toastMessage: '🗑️ تم تفريغ النص بنجاح', toastDuration: 1800 });
    });
    btnCopyInput.addEventListener('click', () => copyToClipboard(mainInput.value, 'تم نسخ النص الكامل 📋'));
    if (btnSaveAsTurn) btnSaveAsTurn.addEventListener('click', saveCurrentTurn);
    btnSubmitCorrect.addEventListener('click', () => handleActiveInputSubmit(false, false));

    // Real-time Auto-Submit while typing (Routes strictly by active input mode)
    mainInput.addEventListener('input', () => {
      state.accumulatedSpeech = mainInput.value.trim();
      state.turnSubmittedForCurrentBuffer = false;
      const isDirectMode = isDirectTranslationMode();
      if (!isDirectMode && !state.autoCorrectEnabled) return;

      clearTimeout(state.typingTimer);
      clearDirectTranslationTimers();
      const text = mainInput.value.trim();

      if (isDirectMode) {
        if (text.length < 2) {
          if (!text) {
            state.lastTranslatedKey = '';
            state.lastDirectTranslation = null;
            if (state.directTransAbortController) {
              try { state.directTransAbortController.abort(); } catch {}
              state.directTransAbortController = null;
              state.directTransInFlightKey = '';
            }
            applyInputModeUI();
          }
          return;
        }
        const detectedScript = detectDominantTextScript(text);
        if (detectedScript === 'ar' && state.inputMode === 'de-ar') {
          state.inputMode = 'ar-de';
          state.lastTranslatedKey = '';
          try { localStorage.setItem('coach_input_mode', 'ar-de'); } catch (_) {}
          applyInputModeUI();
        } else if (detectedScript === 'de' && state.inputMode === 'ar-de') {
          state.inputMode = 'de-ar';
          state.lastTranslatedKey = '';
          try { localStorage.setItem('coach_input_mode', 'de-ar'); } catch (_) {}
          applyInputModeUI();
        }
        state.directTransTimer = setTimeout(() => {
          if (isDirectTranslationMode()) {
            submitDirectTranslation(true);
          }
        }, DIRECT_TRANS_PAUSE_DEBOUNCE_MS);
        return;
      }

      if (text.length < 3) return;
      const isSentenceEnd = /[.!?؟\n]$/.test(text);
      const delay = isSentenceEnd ? 800 : 1200;

      state.typingTimer = setTimeout(() => {
        if (text !== state.lastSubmittedText) {
          handleActiveInputSubmit(true, false);
        }
      }, delay);
    });

    // Enter key submits immediately
    mainInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        clearTimeout(state.typingTimer);
        clearDirectTranslationTimers();
        handleActiveInputSubmit(false, false);
      }
    });

    // Drawer Checkbox Listeners (silent defaults kept cleanly inside ☰ drawer)
    if (chkAutoCorrect) {
      chkAutoCorrect.checked = state.autoCorrectEnabled;
      chkAutoCorrect.addEventListener('change', () => {
        state.autoCorrectEnabled = !!chkAutoCorrect.checked;
        showToast(state.autoCorrectEnabled ? 'تم تفعيل التصحيح التلقائي' : 'تم إيقاف التصحيح التلقائي', 1800);
      });
    }
    if (chkContinuousMic) {
      chkContinuousMic.checked = state.continuousMicEnabled;
      chkContinuousMic.addEventListener('change', () => {
        state.continuousMicEnabled = !!chkContinuousMic.checked;
        showToast(state.continuousMicEnabled ? 'تم تفعيل الاستماع المستمر' : 'تم إيقاف الاستماع المستمر', 1800);
      });
    }
    if (chkAutoTts) {
      chkAutoTts.checked = state.autoTtsEnabled;
      chkAutoTts.addEventListener('change', () => {
        state.autoTtsEnabled = !!chkAutoTts.checked;
        if (!state.autoTtsEnabled) stopSpeaking();
        showToast(state.autoTtsEnabled ? 'تم تفعيل القراءة التلقائية' : 'تم إيقاف القراءة التلقائية 🔇', 1800);
      });
    }

    if (btnStopSpeech) {
      btnStopSpeech.addEventListener('click', () => {
        stopSpeaking();
        showToast('🔇 تم إيقاف قراءة الكلام.', 1500);
      });
    }

    // Section 2 collapsible header & copy original
    if (sec2ToggleHeader) {
      sec2ToggleHeader.addEventListener('click', (e) => {
        if (btnCopyOriginal && (e.target === btnCopyOriginal || btnCopyOriginal.contains(e.target))) {
          return;
        }
        setSection2Expanded(!state.sec2Expanded);
      });
      sec2ToggleHeader.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          if (btnCopyOriginal && (e.target === btnCopyOriginal || btnCopyOriginal.contains(e.target))) {
            return;
          }
          e.preventDefault();
          setSection2Expanded(!state.sec2Expanded);
        }
      });
    }

    if (btnCopyOriginal) {
      btnCopyOriginal.addEventListener('click', (e) => {
        e.stopPropagation();
        const fullOriginal = getFullOriginalText();
        if (fullOriginal) {
          copyToClipboard(fullOriginal, 'تم نسخ النص الأصلي للقطعة 📋');
        } else {
          showToast('لا توجد نصوص لنسخها.', 2000);
        }
      });
    }

    // Section 3 actions
    if (btnSpeakCorrected) {
      btnSpeakCorrected.addEventListener('click', () => {
        if ('speechSynthesis' in window && window.speechSynthesis.speaking) {
          stopSpeaking();
          showToast('تم إيقاف قراءة الكلام ⏹️', 1500);
          return;
        }
        const fullGerman = getFullCorrectedGerman();
        if (fullGerman) {
          btnSpeakCorrected.innerHTML = '<span>⏹️</span><span>إيقاف الصوت</span>';
          speakGerman(fullGerman, () => {
            if (btnSpeakCorrected) btnSpeakCorrected.innerHTML = '<span>🔊</span><span>استمع للقطعة</span>';
          });
        } else {
          showToast('لا توجد جملة لنطقها.', 2000);
        }
      });
    }

    if (btnCopyGerman) {
      btnCopyGerman.addEventListener('click', () => {
        const fullGerman = getFullCorrectedGerman();
        if (fullGerman) {
          copyToClipboard(fullGerman, 'تم نسخ القطعة الألمانية المصححة 📋');
        } else {
          showToast('لا توجد جملة لنسخها.', 2000);
        }
      });
    }

    if (btnCopyArabic) {
      btnCopyArabic.addEventListener('click', () => {
        const fullArabic = getFullArabicTranslation();
        if (fullArabic) {
          copyToClipboard(fullArabic, 'تم نسخ ترجمة القطعة العربية 📋');
        } else {
          showToast('لا توجد ترجمة لنسخها.', 2000);
        }
      });
    }

    if (btnClipCorrected) {
      btnClipCorrected.addEventListener('click', () => {
        const fullGerman = getFullCorrectedGerman();
        const fullArabic = getFullArabicTranslation();
        if (fullGerman) {
          saveClipDirect(fullGerman, fullArabic, 'Passage');
        } else {
          showToast('لا توجد جملة لحفظها.', 2000);
        }
      });
    }
    btnTtsToggleRate.addEventListener('click', () => {
      state.speechRate = state.speechRate === 1.0 ? 0.8 : 1.0;
      btnTtsToggleRate.textContent = `${state.speechRate.toFixed(1)}x`;
      showToast(`تم ضبط سرعة النطق على ${state.speechRate.toFixed(1)}x`, 1500);
    });

    // Inspector buttons
    btnInspSpeak.addEventListener('click', () => {
      if (state.currentWordData) speakGerman(state.currentWordData.german_word || state.currentWordData.word);
    });
    btnInspSaveClip.addEventListener('click', () => {
      if (state.currentWordData) {
        saveClipDirect(state.currentWordData.german_word || state.currentWordData.word, state.currentWordData.arabic_meaning, 'Wort');
      }
    });
    btnInspCopy.addEventListener('click', () => {
      if (state.currentWordData) {
        copyToClipboard(`${state.currentWordData.german_word || state.currentWordData.word} (${state.currentWordData.arabic_meaning})`);
      }
    });

    // Turns
    if (btnRefreshTurns) btnRefreshTurns.addEventListener('click', loadTurns);
    if (btnClearTurns) btnClearTurns.addEventListener('click', clearAllTurnsWithUndo);

    // Assistant
    btnAssistantSend.addEventListener('click', sendAssistantQuestion);
    assistantQuestionInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        sendAssistantQuestion();
      }
    });
    document.querySelectorAll('.btn-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        assistantQuestionInput.value = chip.getAttribute('data-prompt');
        sendAssistantQuestion();
      });
    });

    // Radar
    btnRefreshRadar.addEventListener('click', loadRadarStats);

    // Clips Toolbar
    btnAddClipManual.addEventListener('click', () => {
      const text = prompt('أدخل الكلمة أو التعبير الألماني المراد حفظه (سيتم استخراج الترجمة والشرح بالذكاء الاصطناعي تلقائياً):');
      if (text && text.trim()) {
        saveClipDirect(text.trim(), '', 'Manual');
      }
    });

    btnPasteExplainClip.addEventListener('click', async () => {
      let text = '';
      try {
        text = await navigator.clipboard.readText();
      } catch {
        text = prompt('الصق التعبير أو الجملة الألمانية:');
      }
      if (text && text.trim()) {
        saveClipDirect(text.trim(), '', 'Clipboard');
      }
    });

    btnExportClipsDocx.addEventListener('click', generateAndDownloadDocx);
    btnExportWord.addEventListener('click', generateAndDownloadDocx);

    btnExportClipsJson.addEventListener('click', async () => {
      const res = await fetch('/api/clips');
      const data = await res.json();
      const blob = new Blob([JSON.stringify(data.items || [], null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `german_coach_clips_${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      showToast('✅ تم تصدير الحافظة بصيغة JSON.', 2000);
    });

    btnImportClipsJson.addEventListener('click', () => importJsonFileInput.click());
    importJsonFileInput.addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        try {
          const parsed = JSON.parse(ev.target.result);
          const clipsArr = Array.isArray(parsed) ? parsed : parsed.items || [];
          const res = await fetch('/api/clips/import', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ clips: clipsArr }),
          });
          if (res.ok) {
            loadClips();
            showToast('✅ تم استيراد الحافظة بنجاح.', 2500);
          }
        } catch {
          showToast('❌ ملف JSON غير صالح.', 3000);
        }
      };
      reader.readAsText(file);
    });

    if (clipsFilterAllBtn) {
      clipsFilterAllBtn.addEventListener('click', () => {
        state.clipsFilter = 'all';
        renderClips();
      });
    }
    if (clipsFilterSpecialBtn) {
      clipsFilterSpecialBtn.addEventListener('click', () => {
        state.clipsFilter = 'special';
        renderClips();
      });
    }

    btnClearAllClips.addEventListener('click', async () => {
      if (confirm('هل أنت متأكد من رغبتك في تفريغ الحافظة بالكامل؟')) {
        await fetch('/api/clips', { method: 'DELETE' });
        await loadClips();
        broadcastClipsUpdate();
        showToast('تم تفريغ الحافظة.', 2000);
      }
    });

    // Telegram Backup
    if (btnTelegramBackup) {
      btnTelegramBackup.addEventListener('click', () => {
        setCoachMenuOpen(false);
        triggerTelegramBackup();
      });
    }

    // Click-Only Header Tools & Sections Drawer + Speech Pause Sensitivity Selector
    if (silenceDelaySelect) {
      silenceDelaySelect.value = String(state.silenceDelayMs || 1200);
      silenceDelaySelect.addEventListener('change', () => {
        const val = parseInt(silenceDelaySelect.value, 10) || 1200;
        state.silenceDelayMs = val;
        try { localStorage.setItem('coach_silence_ms', String(val)); } catch (_) {}
        showToast(`🎙️ تم ضبط مهلة التوقف الصوتي على ${(val / 1000).toFixed(1)} ثانية`, 1800);
      });
    }
    if (toggleCoachMenuBtn && coachToolsDrawer) {
      toggleCoachMenuBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        setCoachMenuOpen(!coachToolsDrawer.classList.contains('open'));
      });
      coachToolsDrawer.querySelectorAll('.nav-pill').forEach((link) => {
        link.addEventListener('click', () => {
          setCoachMenuOpen(false);
          if (link.getAttribute('href') === '#sec-2') {
            setSection2Expanded(true);
          }
        });
      });
      if (btnExportWord) {
        btnExportWord.addEventListener('click', () => setCoachMenuOpen(false));
      }
    }

    // Help modal
    if (btnOpenHelp) {
      btnOpenHelp.addEventListener('click', () => {
        setCoachMenuOpen(false);
        helpModal.classList.add('open');
      });
    }
    btnCloseHelp.addEventListener('click', () => helpModal.classList.remove('open'));
    helpModal.addEventListener('click', (e) => {
      if (e.target === helpModal) helpModal.classList.remove('open');
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        setCoachMenuOpen(false);
        helpModal.classList.remove('open');
        return;
      }
      // Keyboard shortcuts (work regardless of OS keyboard layout or textarea focus via e.code)
      if (e.altKey && !e.ctrlKey && !e.metaKey) {
        if (e.code === 'KeyS') {
          e.preventDefault();
          const targetLang = state.isRecording
            ? (state.activeMicLang === 'de-DE' ? 'ar-EG' : 'de-DE')
            : (state.inputMode === 'ar-de' ? 'ar-EG' : 'de-DE');
          if (state.isRecording) {
            switchActiveMicLanguage(targetLang);
          } else {
            state.pendingVoiceCue = {
              type: targetLang === 'ar-EG' ? 'ar' : 'de',
              toast: targetLang === 'ar-EG' ? '🇪🇬 المايك العربي جاهز' : '🇩🇪 المايك الألماني جاهز',
            };
            startRecording(targetLang);
          }
          return;
        }
        if (e.code === 'KeyX') {
          e.preventDefault();
          triggerCleanVoiceReset(state.activeMicLang || 'de-DE');
        }
      }
    });

    // Notice close
    if (micNoticeClose) {
      micNoticeClose.addEventListener('click', () => {
        micNotice.classList.remove('show');
        micNotice.style.display = 'none';
      });
    }
  }

  // ============================================================================
  // Initialization
  // ============================================================================
  document.addEventListener('DOMContentLoaded', () => {
    if (window.parent && window.parent !== window) {
      document.body.classList.add('in-portal');
    }
    enforceBrowserMicLock();
    applyInputModeUI();
    applySec3TabsUI();
    setSection2Expanded(false);
    setupEventListeners();
    setupSelectionPopup();
    checkServerHealth();
    loadTurns();
    loadClips();
    loadRadarStats();
    window.addEventListener('storage', (e) => {
      if (e.key === 'german_clips_updated') {
        loadClips();
      }
    });
    window.addEventListener('pagehide', () => {
      clearMicSilenceTimer();
      if (state.isRecording) stopRecording(true);
    });
    const applyCoachZoom = (pct) => {
      const n = Math.max(70, Math.min(150, parseInt(pct, 10) || 100));
      document.documentElement.style.zoom = String(n / 100);
    };
    try {
      const savedZoom = localStorage.getItem('videos1_zoom_pct_v1');
      if (savedZoom) applyCoachZoom(savedZoom);
    } catch (_) {}
    window.addEventListener('message', (e) => {
      if (e.origin === window.location.origin && e.data && e.data.type === 'portal-tab-hidden') {
        clearMicSilenceTimer();
        if (state.isRecording) stopRecording(true);
      } else if (e.origin === window.location.origin && e.data && e.data.type === 'portal-zoom') {
        applyCoachZoom(e.data.zoomPct);
      } else if (e.origin === window.location.origin && e.data && e.data.type === 'de_coach_clips_updated') {
        loadClips();
      }
    });
  });
})();
