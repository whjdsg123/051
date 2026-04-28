class FallDetectionApp {
    constructor() {
        this.statusInterval = null;
        this.historyInterval = null;
        this.currentPage = 1;
        this.pageSize = 20;
        this.totalPages = 0;
        this.filterStartDate = null;
        this.filterEndDate = null;
        
        this.initElements();
        this.initEventListeners();
        this.startStatusUpdate();
        this.loadHistory();
    }
    
    initElements() {
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.cameraSelect = document.getElementById('camera-select');
        this.systemStatus = document.getElementById('system-status');
        
        this.statFps = document.getElementById('stat-fps');
        this.statPersons = document.getElementById('stat-persons');
        this.statFalls = document.getElementById('stat-falls');
        this.statStatus = document.getElementById('stat-status');
        
        this.alarmOverlay = document.getElementById('alarm-overlay');
        this.alarmTime = document.getElementById('alarm-time');
        this.alarmCamera = document.getElementById('alarm-camera');
        
        this.cooldownPanel = document.getElementById('cooldown-panel');
        this.cooldownProgress = document.getElementById('cooldown-progress');
        this.cooldownTime = document.getElementById('cooldown-time');
        
        this.historyTableBody = document.getElementById('history-table-body');
        this.prevPageBtn = document.getElementById('prev-page');
        this.nextPageBtn = document.getElementById('next-page');
        this.pageInfo = document.getElementById('page-info');
        
        this.filterStartDateInput = document.getElementById('filter-start-date');
        this.filterEndDateInput = document.getElementById('filter-end-date');
        this.filterApplyBtn = document.getElementById('filter-apply');
        this.filterResetBtn = document.getElementById('filter-reset');
        
        this.settingsModal = document.getElementById('settings-modal');
        this.settingsBtn = document.getElementById('settings-btn');
        this.closeSettingsBtn = document.getElementById('close-settings');
        this.cancelSettingsBtn = document.getElementById('cancel-settings');
        this.saveSettingsBtn = document.getElementById('save-settings');
        
        this.screenshotModal = document.getElementById('screenshot-modal');
        this.screenshotImg = document.getElementById('screenshot-img');
        this.closeScreenshotBtn = document.getElementById('close-screenshot');
        
        this.testNotificationBtn = document.getElementById('test-notification-btn');
        this.testResult = document.getElementById('test-result');
    }
    
    initEventListeners() {
        this.startBtn.addEventListener('click', () => this.startDetection());
        this.stopBtn.addEventListener('click', () => this.stopDetection());
        
        this.settingsBtn.addEventListener('click', () => this.openSettings());
        this.closeSettingsBtn.addEventListener('click', () => this.closeSettings());
        this.cancelSettingsBtn.addEventListener('click', () => this.closeSettings());
        this.saveSettingsBtn.addEventListener('click', () => this.saveSettings());
        
        this.closeScreenshotBtn.addEventListener('click', () => this.closeScreenshot());
        
        this.filterApplyBtn.addEventListener('click', () => this.applyFilters());
        this.filterResetBtn.addEventListener('click', () => this.resetFilters());
        
        this.prevPageBtn.addEventListener('click', () => this.prevPage());
        this.nextPageBtn.addEventListener('click', () => this.nextPage());
        
        this.testNotificationBtn.addEventListener('click', () => this.testNotification());
        
        this.settingsModal.addEventListener('click', (e) => {
            if (e.target === this.settingsModal) {
                this.closeSettings();
            }
        });
        
        this.screenshotModal.addEventListener('click', (e) => {
            if (e.target === this.screenshotModal) {
                this.closeScreenshot();
            }
        });
    }
    
    async startDetection() {
        const cameraId = parseInt(this.cameraSelect.value);
        const cameraName = this.cameraSelect.options[this.cameraSelect.selectedIndex].text;
        
        try {
            const response = await fetch('/api/start', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    camera_id: cameraId,
                    camera_name: cameraName
                })
            });
            
            const result = await response.json();
            
            if (result.success) {
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                this.cameraSelect.disabled = true;
                this.updateSystemStatus('running', '系统运行中');
            }
        } catch (error) {
            console.error('Failed to start detection:', error);
            alert('启动检测失败，请检查连接');
        }
    }
    
    async stopDetection() {
        try {
            const response = await fetch('/api/stop', {
                method: 'POST'
            });
            
            const result = await response.json();
            
            if (result.success) {
                this.startBtn.disabled = false;
                this.stopBtn.disabled = true;
                this.cameraSelect.disabled = false;
                this.updateSystemStatus('stopped', '系统已停止');
            }
        } catch (error) {
            console.error('Failed to stop detection:', error);
        }
    }
    
    startStatusUpdate() {
        this.statusInterval = setInterval(() => this.updateStatus(), 1000);
    }
    
    stopStatusUpdate() {
        if (this.statusInterval) {
            clearInterval(this.statusInterval);
            this.statusInterval = null;
        }
    }
    
    async updateStatus() {
        try {
            const response = await fetch('/api/status');
            const status = await response.json();
            
            this.statFps.textContent = status.stats.fps.toFixed(2);
            this.statPersons.textContent = status.detection_count;
            this.statFalls.textContent = status.stats.fall_count;
            
            if (status.running) {
                this.statStatus.textContent = '运行中';
                this.statStatus.className = 'stat-value status-running';
            } else {
                this.statStatus.textContent = '停止';
                this.statStatus.className = 'stat-value status-stopped';
            }
            
            if (status.alarm.active) {
                this.showAlarm(status.alarm);
            } else {
                this.hideAlarm();
            }
            
            if (status.alarm.cooldown_remaining > 0) {
                this.showCooldown(status.alarm.cooldown_remaining);
            } else {
                this.hideCooldown();
            }
            
        } catch (error) {
            console.error('Failed to update status:', error);
        }
    }
    
    showAlarm(alarmData) {
        this.alarmOverlay.classList.remove('hidden');
        
        if (alarmData.last_alarm_data) {
            this.alarmTime.textContent = `检测时间: ${alarmData.last_alarm_data.timestamp}`;
            this.alarmCamera.textContent = `摄像头: ${alarmData.last_alarm_data.camera_name}`;
        }
        
        this.updateSystemStatus('alarm', '⚠️ 摔倒报警!');
    }
    
    hideAlarm() {
        this.alarmOverlay.classList.add('hidden');
    }
    
    showCooldown(remaining) {
        this.cooldownPanel.classList.remove('hidden');
        
        const cooldownSeconds = 30;
        const percentage = ((cooldownSeconds - remaining) / cooldownSeconds) * 100;
        this.cooldownProgress.style.width = `${percentage}%`;
        this.cooldownTime.textContent = `剩余: ${Math.ceil(remaining)}秒`;
    }
    
    hideCooldown() {
        this.cooldownPanel.classList.add('hidden');
    }
    
    updateSystemStatus(type, text) {
        this.systemStatus.textContent = text;
        this.systemStatus.className = 'status-badge';
        
        switch (type) {
            case 'running':
                this.systemStatus.classList.add('status-running');
                break;
            case 'alarm':
                this.systemStatus.classList.add('status-alarm');
                break;
            default:
                this.systemStatus.classList.add('status-stopped');
        }
    }
    
    async loadHistory() {
        let url = `/api/events?page=${this.currentPage}&limit=${this.pageSize}`;
        
        if (this.filterStartDate) {
            url += `&start_date=${this.filterStartDate}`;
        }
        if (this.filterEndDate) {
            url += `&end_date=${this.filterEndDate}`;
        }
        
        try {
            const response = await fetch(url);
            const data = await response.json();
            
            this.totalPages = data.pages;
            this.renderHistoryTable(data.events);
            this.updatePagination();
            
        } catch (error) {
            console.error('Failed to load history:', error);
            this.historyTableBody.innerHTML = `
                <tr><td colspan="7" class="empty-cell">加载失败，请稍后重试</td></tr>
            `;
        }
    }
    
    renderHistoryTable(events) {
        if (events.length === 0) {
            this.historyTableBody.innerHTML = `
                <tr><td colspan="7" class="empty-cell">暂无报警记录</td></tr>
            `;
            return;
        }
        
        const html = events.map(event => `
            <tr>
                <td>${event.id}</td>
                <td>${this.formatDateTime(event.event_time)}</td>
                <td>${event.camera_name || `摄像头 ${event.camera_id}`}</td>
                <td>${(event.confidence * 100).toFixed(1)}%</td>
                <td>
                    ${event.screenshot_path ? 
                        `<button class="btn btn-secondary" onclick="app.viewScreenshot('${event.screenshot_path}')">查看</button>` : 
                        '无'}
                </td>
                <td>
                    <span class="${event.notification_sent ? 'status-running' : 'status-stopped'}" 
                          style="padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem;">
                        ${event.notification_sent ? '已发送' : '未发送'}
                    </span>
                </td>
                <td>
                    <button class="btn btn-danger" onclick="app.deleteEvent(${event.id})">删除</button>
                </td>
            </tr>
        `).join('');
        
        this.historyTableBody.innerHTML = html;
    }
    
    formatDateTime(dateStr) {
        try {
            const date = new Date(dateStr);
            return date.toLocaleString('zh-CN', {
                year: 'numeric',
                month: '2-digit',
                day: '2-digit',
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit'
            });
        } catch (e) {
            return dateStr;
        }
    }
    
    updatePagination() {
        this.pageInfo.textContent = `第 ${this.currentPage} 页 / 共 ${this.totalPages} 页`;
        this.prevPageBtn.disabled = this.currentPage <= 1;
        this.nextPageBtn.disabled = this.currentPage >= this.totalPages;
    }
    
    prevPage() {
        if (this.currentPage > 1) {
            this.currentPage--;
            this.loadHistory();
        }
    }
    
    nextPage() {
        if (this.currentPage < this.totalPages) {
            this.currentPage++;
            this.loadHistory();
        }
    }
    
    applyFilters() {
        this.filterStartDate = this.filterStartDateInput.value || null;
        this.filterEndDate = this.filterEndDateInput.value || null;
        this.currentPage = 1;
        this.loadHistory();
    }
    
    resetFilters() {
        this.filterStartDateInput.value = '';
        this.filterEndDateInput.value = '';
        this.filterStartDate = null;
        this.filterEndDate = null;
        this.currentPage = 1;
        this.loadHistory();
    }
    
    openSettings() {
        this.loadCurrentSettings();
        this.settingsModal.classList.remove('hidden');
    }
    
    closeSettings() {
        this.settingsModal.classList.add('hidden');
    }
    
    async loadCurrentSettings() {
        try {
            const response = await fetch('/api/settings');
            const settings = await response.json();
            
            document.getElementById('setting-width-ratio').value = settings.fall_detection.width_height_ratio_threshold;
            document.getElementById('setting-head-drop').value = settings.fall_detection.head_height_drop_threshold;
            document.getElementById('setting-torso-angle').value = settings.fall_detection.torso_angle_threshold;
            document.getElementById('setting-consecutive-frames').value = settings.fall_detection.consecutive_frames;
            document.getElementById('setting-cooldown').value = settings.fall_detection.cooldown_seconds;
            document.getElementById('setting-confidence').value = settings.detection.confidence_threshold;
            
        } catch (error) {
            console.error('Failed to load settings:', error);
        }
    }
    
    async saveSettings() {
        const settings = {
            fall_detection: {
                width_height_ratio_threshold: parseFloat(document.getElementById('setting-width-ratio').value),
                head_height_drop_threshold: parseFloat(document.getElementById('setting-head-drop').value),
                torso_angle_threshold: parseInt(document.getElementById('setting-torso-angle').value),
                consecutive_frames: parseInt(document.getElementById('setting-consecutive-frames').value),
                cooldown_seconds: parseInt(document.getElementById('setting-cooldown').value)
            },
            detection: {
                confidence_threshold: parseFloat(document.getElementById('setting-confidence').value)
            }
        };
        
        alert('设置保存成功（注：当前实现为前端模拟，重启后会重置）');
        this.closeSettings();
    }
    
    async testNotification() {
        this.testResult.classList.remove('hidden', 'success', 'error');
        this.testResult.textContent = '正在发送测试通知...';
        
        try {
            const response = await fetch('/api/test-notification', {
                method: 'POST'
            });
            
            const result = await response.json();
            
            if (result.any_success) {
                this.testResult.className = 'test-result success';
                this.testResult.textContent = `测试通知发送成功! 通知方式: ${result.notification_type}`;
            } else {
                this.testResult.className = 'test-result error';
                const errors = result.notifications
                    .filter(n => !n.success)
                    .map(n => n.error)
                    .join('; ');
                this.testResult.textContent = `发送失败: ${errors || '未知错误'}`;
            }
            
        } catch (error) {
            this.testResult.className = 'test-result error';
            this.testResult.textContent = `请求失败: ${error.message}`;
        }
    }
    
    viewScreenshot(path) {
        const filename = path.split(/[\\/]/).pop();
        this.screenshotImg.src = `/screenshots/${filename}`;
        this.screenshotModal.classList.remove('hidden');
    }
    
    closeScreenshot() {
        this.screenshotModal.classList.add('hidden');
    }
    
    async deleteEvent(eventId) {
        if (!confirm('确定要删除这条报警记录吗？此操作不可恢复。')) {
            return;
        }
        
        try {
            const response = await fetch(`/api/events/${eventId}`, {
                method: 'DELETE'
            });
            
            const result = await response.json();
            
            if (result.success) {
                this.loadHistory();
            } else {
                alert('删除失败');
            }
            
        } catch (error) {
            console.error('Failed to delete event:', error);
            alert('删除失败');
        }
    }
}

const app = new FallDetectionApp();
