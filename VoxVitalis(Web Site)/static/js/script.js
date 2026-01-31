document.addEventListener('DOMContentLoaded', () => {
    // --- ELEMENTS ---
    const form = document.getElementById('analysis-form');
    const tabs = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileNameDisplay = document.getElementById('file-name');
    const recordBtn = document.getElementById('record-btn');
    const recordStatus = document.getElementById('record-status');
    const audioPlayback = document.getElementById('audio-playback');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resetBtn = document.getElementById('reset-btn');
    const downloadBtn = document.getElementById('download-btn');

    // Panels
    const inputPanel = document.querySelector('.input-panel');
    const resultsPanel = document.getElementById('results-section');
    const loader = document.getElementById('loader');

    // Chart Globals
    let comparisonChart = null;
    let currentFile = null;
    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;

    // --- TABS & UI ---
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            tab.classList.add('active');
            document.getElementById(`${tab.dataset.tab}-tab`).classList.add('active');
        });
    });

    // --- UPLOAD HANDLERS ---
    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        handleFile(e.dataTransfer.files[0]);
    });

    function handleFile(file) {
        if (!file || !file.type.startsWith('audio/')) {
            alert("Please select a valid audio file.");
            return;
        }
        currentFile = file;
        fileNameDisplay.textContent = file.name;
        analyzeBtn.disabled = false;
    }

    // --- RECORDING HANDLERS ---
    // Custom WAV Recorder using AudioContext
    let audioContext = null;
    let mediaStream = null;
    let scriptProcessor = null;
    let inputSource = null;
    let recordedBuffers = [];
    let recordingLength = 0;
    const sampleRate = 44100;

    recordBtn.addEventListener('click', async () => {
        if (!isRecording) {
            startRecording();
        } else {
            stopRecording();
        }
    });

    async function startRecording() {
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sampleRate });
            inputSource = audioContext.createMediaStreamSource(mediaStream);

            // Buffer size 4096, 1 input channel, 1 output channel
            scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);

            recordedBuffers = [];
            recordingLength = 0;

            scriptProcessor.onaudioprocess = (e) => {
                if (!isRecording) return;
                const channelData = e.inputBuffer.getChannelData(0); // Mono
                // Clone data
                recordedBuffers.push(new Float32Array(channelData));
                recordingLength += channelData.length;
            };

            inputSource.connect(scriptProcessor);
            scriptProcessor.connect(audioContext.destination);

            isRecording = true;
            recordBtn.classList.add('recording');
            recordStatus.textContent = "Recording... (Tap to stop)";
            recordStatus.style.color = "var(--danger)";

        } catch (err) {
            alert("Microphone access denied or error: " + err);
            console.error(err);
        }
    }

    function stopRecording() {
        if (!isRecording) return;

        isRecording = false;
        recordBtn.classList.remove('recording');
        recordStatus.textContent = "Recording Complete";
        recordStatus.style.color = "var(--text-muted)";

        // Stop tracks
        if (mediaStream) {
            mediaStream.getTracks().forEach(track => track.stop());
        }

        // Disconnect nodes
        if (inputSource) inputSource.disconnect();
        if (scriptProcessor) scriptProcessor.disconnect();
        if (audioContext) audioContext.close();

        // Encode to WAV
        const wavBlob = encodeWAV(recordedBuffers, recordingLength);
        const audioUrl = URL.createObjectURL(wavBlob);

        audioPlayback.src = audioUrl;
        audioPlayback.hidden = false;

        currentFile = new File([wavBlob], "recorded_audio.wav", { type: 'audio/wav' });
        analyzeBtn.disabled = false;
    }

    function encodeWAV(buffers, length) {
        const buffer = new Float32Array(length);
        let offset = 0;
        for (let i = 0; i < buffers.length; i++) {
            buffer.set(buffers[i], offset);
            offset += buffers[i].length;
        }

        const bufferView = new DataView(new ArrayBuffer(44 + buffer.length * 2));

        // RIFF chunk descriptor
        writeString(bufferView, 0, 'RIFF');
        bufferView.setUint32(4, 36 + buffer.length * 2, true);
        writeString(bufferView, 8, 'WAVE');

        // fmt sub-chunk
        writeString(bufferView, 12, 'fmt ');
        bufferView.setUint32(16, 16, true);
        bufferView.setUint16(20, 1, true); // PCM
        bufferView.setUint16(22, 1, true); // Mono
        bufferView.setUint32(24, sampleRate, true);
        bufferView.setUint32(28, sampleRate * 2, true);
        bufferView.setUint16(32, 2, true); // block align
        bufferView.setUint16(34, 16, true); // bits per sample

        // data sub-chunk
        writeString(bufferView, 36, 'data');
        bufferView.setUint32(40, buffer.length * 2, true);

        // Write PCM samples
        floatTo16BitPCM(bufferView, 44, buffer);

        return new Blob([bufferView], { type: 'audio/wav' });
    }

    function floatTo16BitPCM(output, offset, input) {
        for (let i = 0; i < input.length; i++, offset += 2) {
            const s = Math.max(-1, Math.min(1, input[i]));
            output.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        }
    }

    function writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }

    // --- ANALYZE ---
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!currentFile) return;

        // UI State Change
        inputPanel.classList.add('hidden');
        resultsPanel.classList.add('hidden');
        loader.classList.remove('hidden');

        const formData = new FormData();
        formData.append('audio_file', currentFile);
        formData.append('age', document.getElementById('age-input').value);
        formData.append('gender', document.getElementById('gender-input').value);

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) throw new Error(data.error || "Server Error");

            showResults(data);

        } catch (error) {
            alert("Error: " + error.message);
            loader.classList.add('hidden');
            inputPanel.classList.remove('hidden');
        }
    });

    // --- RESULTS ---
    function showResults(data) {
        loader.classList.add('hidden');
        resultsPanel.classList.remove('hidden');

        const statusDiv = document.getElementById('result-status');

        // Prediction Display
        if (data.prediction === 1) {
            statusDiv.innerHTML = `
                <h3 style="color: var(--danger)">⚠️ SIGNS OF ALZHEIMER'S DETECTED</h3>
                <p>AI Model indicates valid markers with <strong>${(data.prob_sick * 100).toFixed(1)}%</strong> confidence.</p>
            `;
            statusDiv.className = "result-status status-danger";
        } else {
            statusDiv.innerHTML = `
                <h3 style="color: var(--success)">✅ HEALTHY PATTERN DETECTED</h3>
                <p>Speech patterns align with healthy control group by <strong>${(data.prob_healthy * 100).toFixed(1)}%</strong>.</p>
            `;
            statusDiv.className = "result-status status-success";
        }

        // Stats
        document.getElementById('stat-speed').textContent = data.features.Konusma_Hizi.toFixed(2);
        document.getElementById('stat-pauses').textContent = data.features.Duraksama_Sayisi;
        document.getElementById('stat-ttr').textContent = data.features.TTR_Orani.toFixed(2);
        document.getElementById('stat-pitch').textContent = data.features.Pitch_Std.toFixed(2);

        // Transcript
        document.getElementById('transcript-text').textContent = data.transcript;

        // Render Chart
        renderChart(data);
    }

    function renderChart(data) {
        const ctx = document.getElementById('comparisonChart').getContext('2d');

        if (comparisonChart) {
            comparisonChart.destroy();
        }

        const userFeatures = data.features;
        const benchmarks = data.benchmarks;

        comparisonChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: ['Speech Speed (w/s)', 'Pauses (count)', 'Vocabulary (TTR)', 'Pitch Var. (Hz)'],
                datasets: [
                    {
                        label: 'Patient Data',
                        data: [
                            userFeatures.Konusma_Hizi,
                            userFeatures.Duraksama_Sayisi,
                            userFeatures.TTR_Orani,
                            userFeatures.Pitch_Std
                        ],
                        backgroundColor: 'rgba(0, 242, 195, 0.6)', // Primary
                        borderColor: 'rgba(0, 242, 195, 1)',
                        borderWidth: 1
                    },
                    {
                        label: 'Healthy Avg. (Age/Gender Adjusted)',
                        data: [
                            benchmarks.speech_speed,
                            benchmarks.pause_count,
                            benchmarks.ttr,
                            benchmarks.pitch_std
                        ],
                        backgroundColor: 'rgba(129, 140, 171, 0.3)', // Muted
                        borderColor: 'rgba(129, 140, 171, 1)',
                        borderWidth: 1,
                        type: 'line'
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.1)' },
                        ticks: { color: '#818cab' }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: '#818cab' }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: '#fff' }
                    },
                    title: {
                        display: true,
                        text: 'Biomarker Comparison',
                        color: '#fff',
                        font: { size: 16 }
                    }
                }
            }
        });
    }

    // --- ACTIONS ---
    resetBtn.addEventListener('click', () => {
        location.reload();
    });

    downloadBtn.addEventListener('click', () => {
        window.print();
    });
});
