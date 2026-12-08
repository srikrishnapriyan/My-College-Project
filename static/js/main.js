// ============================================================================
// GLOBAL UTILITIES
// ============================================================================

function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 1rem 1.5rem;
        background-color: ${type === 'success' ? '#27AE60' : type === 'error' ? '#E74C3C' : '#3498db'};
        color: white;
        border-radius: 5px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
        z-index: 10000;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
    });
}

// ============================================================================
// FILE UPLOAD HANDLING
// ============================================================================

class FileUploadHandler {
    constructor() {
        this.uploadBox = document.getElementById('uploadBox');
        this.fileInput = document.getElementById('fileInput');
        this.uploadBtn = document.getElementById('uploadBtn');
        this.clearBtn = document.getElementById('clearBtn');
        this.fileInfo = document.getElementById('fileInfo');
        this.fileName = document.getElementById('fileName');
        this.fileSize = document.getElementById('fileSize');
        this.loadingOverlay = document.getElementById('loadingOverlay');
        this.errorAlert = document.getElementById('errorAlert');
        this.errorMessage = document.getElementById('errorMessage');
        
        this.selectedFile = null;
        this.init();
    }
    
    init() {
        if (!this.uploadBox) return;
        
        this.uploadBox.addEventListener('click', () => this.fileInput.click());
        this.uploadBox.addEventListener('dragover', (e) => this.handleDragOver(e));
        this.uploadBox.addEventListener('dragleave', () => this.handleDragLeave());
        this.uploadBox.addEventListener('drop', (e) => this.handleDrop(e));
        
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        this.clearBtn.addEventListener('click', () => this.clearFile());
        this.uploadBtn.addEventListener('click', () => this.uploadFile());
    }
    
    handleDragOver(e) {
        e.preventDefault();
        this.uploadBox.style.borderColor = '#27AE60';
        this.uploadBox.style.backgroundColor = '#f0f9f4';
    }
    
    handleDragLeave() {
        this.uploadBox.style.borderColor = '#BDC3C7';
        this.uploadBox.style.backgroundColor = '#fff';
    }
    
    handleDrop(e) {
        e.preventDefault();
        this.handleDragLeave();
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            this.processFile(files[0]);
        }
    }
    
    handleFileSelect(e) {
        if (e.target.files.length > 0) {
            this.processFile(e.target.files[0]);
        }
    }
    
    processFile(file) {
        if (!file.name.endsWith('.csv')) {
            this.showError('Please upload a CSV file');
            return;
        }
        
        if (file.size > 16 * 1024 * 1024) {
            this.showError('File size must be less than 16 MB');
            return;
        }
        
        this.selectedFile = file;
        this.fileName.textContent = file.name;
        this.fileSize.textContent = formatBytes(file.size);
        
        this.fileInfo.style.display = 'block';
        this.uploadBtn.disabled = false;
        this.clearBtn.style.display = 'inline-block';
        this.errorAlert.style.display = 'none';
        
        showNotification('File selected successfully', 'success');
    }
    
    clearFile() {
        this.selectedFile = null;
        this.fileInput.value = '';
        this.fileInfo.style.display = 'none';
        this.uploadBtn.disabled = true;
        this.clearBtn.style.display = 'none';
        this.errorAlert.style.display = 'none';
    }
    
    async uploadFile() {
        if (!this.selectedFile) return;
        
        const formData = new FormData();
        formData.append('file', this.selectedFile);
        
        this.loadingOverlay.style.display = 'flex';
        this.errorAlert.style.display = 'none';
        this.uploadBtn.disabled = true;
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                showNotification('Analysis complete!', 'success');
                setTimeout(() => {
                    window.location.href = '/results/' + data.sample_id;
                }, 500);
            } else {
                this.showError(data.error || 'Analysis failed');
                this.loadingOverlay.style.display = 'none';
                this.uploadBtn.disabled = false;
            }
        } catch (error) {
            this.showError('Network error. Please try again.');
            this.loadingOverlay.style.display = 'none';
            this.uploadBtn.disabled = false;
        }
    }
    
    showError(message) {
        this.errorMessage.textContent = message;
        this.errorAlert.style.display = 'block';
        showNotification(message, 'error');
    }
}

// ============================================================================
// RESULTS PAGE TABS
// ============================================================================

class TabManager {
    constructor() {
        this.tabBtns = document.querySelectorAll('.tab-btn');
        this.tabContents = document.querySelectorAll('.tab-content');
        this.init();
    }
    
    init() {
        if (this.tabBtns.length === 0) return;
        
        this.tabBtns.forEach(btn => {
            btn.addEventListener('click', () => this.switchTab(btn));
        });
    }
    
    switchTab(activeBtn) {
        this.tabBtns.forEach(btn => btn.classList.remove('active'));
        this.tabContents.forEach(content => content.classList.remove('active'));
        
        activeBtn.classList.add('active');
        const targetTab = document.getElementById(activeBtn.dataset.tab + '-tab');
        if (targetTab) {
            targetTab.classList.add('active');
        }
    }
}

// ============================================================================
// STATS LOADER
// ============================================================================

async function loadStats() {
    const statsElement = document.getElementById('total-predictions');
    if (!statsElement) return;
    
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        
        statsElement.textContent = data.total_predictions;
        
        animateNumber(statsElement, 0, data.total_predictions, 1000);
    } catch (error) {
        statsElement.textContent = '0';
    }
}

function animateNumber(element, start, end, duration) {
    const range = end - start;
    const increment = range / (duration / 16);
    let current = start;
    
    const timer = setInterval(() => {
        current += increment;
        if (current >= end) {
            element.textContent = end;
            clearInterval(timer);
        } else {
            element.textContent = Math.floor(current);
        }
    }, 16);
}

// ============================================================================
// SMOOTH SCROLL
// ============================================================================

document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// ============================================================================
// ANIMATIONS
// ============================================================================

const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
`;
document.head.appendChild(style);

// ============================================================================
// INITIALIZE ON PAGE LOAD
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    new FileUploadHandler();
    new TabManager();
    loadStats();
    
    const cards = document.querySelectorAll('.stat-card, .feature-card, .step');
    cards.forEach((card, index) => {
        card.style.animation = `fadeIn 0.5s ease ${index * 0.1}s both`;
    });
});

// ============================================================================
// EXPORT
// ============================================================================

window.HCCDetection = {
    showNotification,
    formatBytes,
    formatDate
};