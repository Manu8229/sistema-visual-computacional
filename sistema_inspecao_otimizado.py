"""
Sistema de Inspeção Visual Otimizado - Versão 3.0
==================================================
Integra todas as otimizações implementadas:
- Config Manager robusto com backup
- Cache inteligente LRU com disco
- Buffer Pool OpenCV para memória
- Threading assíncrono para UI responsiva
- Vectorização NumPy para performance
- Monitoramento de recursos integrado

Performance esperada: 3-5x mais rápido, 50% menos memória
"""

import sys
import os
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import traceback
from datetime import datetime
import warnings

# Suprimir warnings para interface limpa
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Imports dos módulos otimizados
try:
    from config_manager import ConfigurationManager, get_config, save_config, get_setting, set_setting
    from image_cache import ImageCache, get_cached_reference, load_and_preprocess_reference
    from buffer_pool import (OpenCVBufferPool, BufferContext, resize_with_pool, 
                            convert_color_with_pool, subtract_with_pool, canny_with_pool)
    from async_threading import (AsyncTaskManager, WorkerPriority, initialize_async_system, 
                               submit_async_task, shutdown_async_system)
    OPTIMIZATIONS_AVAILABLE = True
    # print("[OK] Todos os modulos de otimizacao carregados")
except ImportError as e:
    # print(f"[AVISO] Erro ao importar modulos de otimizacao: {e}")
    # print("[INFO] Executando em modo compatibilidade...")
    OPTIMIZATIONS_AVAILABLE = False

# PyQt6 imports
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QProgressBar, QMessageBox, QSlider, QTextEdit, QTabWidget,
    QGroupBox, QCheckBox, QSpinBox, QInputDialog, QScrollArea
)
from PyQt6.QtGui import QPixmap, QImage, QFont, QColor
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject


class PerformanceMonitor(QObject):
    """Monitor de performance integrado"""
    
    stats_updated = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.stats = {
            'processing_times': [],
            'memory_usage': [],
            'cache_stats': {},
            'buffer_stats': {},
            'task_stats': {},
            'start_time': time.time()
        }
        
        # Timer para atualizações periódicas
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_stats)
        self.timer.start(2000)  # Atualizar a cada 2 segundos
    
    def record_processing_time(self, operation: str, duration: float):
        """Registra tempo de processamento"""
        self.stats['processing_times'].append({
            'operation': operation,
            'duration': duration,
            'timestamp': datetime.now().isoformat()
        })
        
        # Manter apenas últimos 100 registros
        if len(self.stats['processing_times']) > 100:
            self.stats['processing_times'] = self.stats['processing_times'][-100:]
    
    def update_stats(self):
        """Atualiza estatísticas de todos os componentes"""
        try:
            if not OPTIMIZATIONS_AVAILABLE:
                return
                
            # Importar componentes globais com verificação
            try:
                from image_cache import image_cache
                self.stats['cache_stats'] = image_cache.get_cache_stats()
            except Exception:
                self.stats['cache_stats'] = {}
            
            try:
                from buffer_pool import buffer_pool
                self.stats['buffer_stats'] = buffer_pool.get_pool_stats()
            except Exception:
                self.stats['buffer_stats'] = {}
            
            try:
                from async_threading import get_task_manager
                task_manager = get_task_manager()
                if task_manager:
                    self.stats['task_stats'] = task_manager.get_system_stats()
                else:
                    self.stats['task_stats'] = {}
            except Exception:
                self.stats['task_stats'] = {}
            
            # Emitir sinal de atualização
            self.stats_updated.emit(self.stats.copy())
            
        except Exception as e:
            print(f"⚠️ Erro ao atualizar estatísticas: {e}")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Retorna resumo de performance"""
        if not self.stats['processing_times']:
            return {'error': 'Nenhum dado de performance disponível'}
        
        # Calcular médias e totais
        recent_times = [item['duration'] for item in self.stats['processing_times'][-20:]]
        avg_time = np.mean(recent_times) if recent_times else 0
        total_operations = len(self.stats['processing_times'])
        uptime = time.time() - self.stats['start_time']
        
        # Evitar divisão por zero
        ops_per_minute = 0
        if uptime > 0 and total_operations > 0:
            ops_per_minute = round(total_operations / (uptime / 60), 2)
        
        return {
            'performance': {
                'avg_processing_time': round(avg_time, 3),
                'total_operations': total_operations,
                'operations_per_minute': ops_per_minute,
                'uptime_minutes': round(uptime / 60, 2)
            },
            'cache': self.stats.get('cache_stats', {}),
            'buffers': self.stats.get('buffer_stats', {}),
            'tasks': self.stats.get('task_stats', {})
        }


class AutoDirectoryManager:
    """Gerenciador automático de diretórios do sistema"""
    
    def __init__(self):
        self.base_dir = Path.cwd()
        self.directories = self.detect_directories()
        
    def detect_directories(self) -> Dict[str, Optional[Path]]:
        """Detecta automaticamente os diretórios padrão"""
        directories = {
            'normal': None,
            'shape': None,
            'reference': None
        }
        
        # Possíveis localizações para pasta normal
        normal_candidates = [
            self.base_dir / "imagens" / "normal",
            self.base_dir / "normal",
            self.base_dir / "Normal",
            self.base_dir / "Imagens_Normal"
        ]
        
        # Possíveis localizações para pasta shape
        shape_candidates = [
            self.base_dir / "imagens" / "shape", 
            self.base_dir / "shape",
            self.base_dir / "Shape",
            self.base_dir / "Imagens_Shape"
        ]
        
        # Possíveis localizações para pasta de referência
        reference_candidates = [
            self.base_dir / "Imagens Shape Aprovadas",
            self.base_dir / "imagens_aprovadas",
            self.base_dir / "referencias", 
            self.base_dir / "Referencias",
            self.base_dir / "approved"
        ]
        
        # Detectar pasta normal
        for candidate in normal_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['normal'] = candidate
                break
                
        # Detectar pasta shape
        for candidate in shape_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['shape'] = candidate
                break
                
        # Detectar pasta de referência
        for candidate in reference_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['reference'] = candidate
                break
        
        return directories
    
    def has_images(self, directory: Path) -> bool:
        """Verifica se o diretório contém imagens"""
        if not directory.exists():
            return False
            
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for ext in image_extensions:
            if list(directory.glob(f"*{ext}")) or list(directory.glob(f"*{ext.upper()}")):
                return True
        return False
    
    def get_image_count(self, directory_type: str) -> int:
        """Retorna número de imagens em um diretório"""
        directory = self.directories.get(directory_type)
        if not directory or not directory.exists():
            return 0
            
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        count = 0
        
        for ext in image_extensions:
            count += len(list(directory.glob(f"*{ext}")))
            count += len(list(directory.glob(f"*{ext.upper()}")))
            
        return count
    
    def get_status_summary(self) -> Dict[str, Any]:
        """Retorna resumo do status dos diretórios"""
        return {
            'normal': {
                'path': str(self.directories['normal']) if self.directories['normal'] else None,
                'exists': self.directories['normal'] is not None,
                'count': self.get_image_count('normal')
            },
            'shape': {
                'path': str(self.directories['shape']) if self.directories['shape'] else None,
                'exists': self.directories['shape'] is not None, 
                'count': self.get_image_count('shape')
            },
            'reference': {
                'path': str(self.directories['reference']) if self.directories['reference'] else None,
                'exists': self.directories['reference'] is not None,
                'count': self.get_image_count('reference')
            }
        }


class OptimizedImageProcessor:
    """Processador de imagens otimizado com cache e buffer pool"""
    
    def __init__(self, config_manager: ConfigurationManager):
        self.config_manager = config_manager
        self.cache = ImageCache(max_cache_size=get_setting('performance.cache_size', 100))
        self.buffer_pool = OpenCVBufferPool(max_buffers_per_size=get_setting('performance.buffer_size', 10))
        
        # Configurações otimizadas
        self.target_size = (800, 600)  # Resolução otimizada
        self.border_margin = get_setting('margem_bordas', 50)
        self.sensitivity = get_setting('sensibilidade', 3.66)
        
        print("🚀 Processador otimizado inicializado")
    
    def preprocess_reference_images(self, reference_dir: str, progress_callback=None):
        """Pré-processa e cachea todas as imagens de referência"""
        reference_path = Path(reference_dir)
        image_files = list(reference_path.glob('**/*.jpg')) + \
                     list(reference_path.glob('**/*.jpeg')) + \
                     list(reference_path.glob('**/*.png'))
        
        print(f"📂 Pré-processando {len(image_files)} imagens de referência...")
        
        processed_references = []
        
        for i, img_path in enumerate(image_files):
            try:
                # Usar cache para pré-processamento
                ref_data = get_cached_reference(str(img_path), self.target_size)
                processed_references.append(ref_data)
                
                if progress_callback and i % 5 == 0:
                    progress = int((i / len(image_files)) * 100)
                    progress_callback(progress)
                    
            except Exception as e:
                print(f"⚠️ Erro ao processar referência {img_path.name}: {e}")
        
        if progress_callback:
            progress_callback(100)
        
        print(f"✅ {len(processed_references)} referências pré-processadas e cacheadas")
        return processed_references
    
    def vectorized_comparison(self, img_current: np.ndarray, 
                            reference_images: List[Dict]) -> Tuple[float, np.ndarray, Dict]:
        """
        Comparação vetorizada usando NumPy para máxima performance
        CORRIGIDO: Remove qualquer verificação de nome/path para auto-aprovação
        """
        
        best_similarity = 0
        best_reference = None
        best_diff_mask = None
        
        # Converter imagem atual para tons de cinza com buffer pool
        current_gray = convert_color_with_pool(img_current, cv2.COLOR_BGR2GRAY)
        
        # Redimensionar com buffer pool
        current_resized = resize_with_pool(current_gray, self.target_size)
        
        # Vectorizar comparações
        similarities = []
        difference_masks = []
        
        with BufferContext(self.buffer_pool, self.target_size[1], self.target_size[0], 1) as temp_buffer:
            
            for ref_data in reference_images:
                try:
                    ref_gray = ref_data['gray']
                    
                    # MÉTODO 1: Template matching otimizado
                    result = cv2.matchTemplate(current_resized, ref_gray, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    similarities.append(max_val)
                    
                    # MÉTODO 2: Diferença absoluta vetorizada
                    diff = subtract_with_pool(current_resized, ref_gray)
                    
                    # MÉTODO 3: Threshold combinado com Canny (vetorizado)
                    _, thresh_diff = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
                    
                    # Detecção de bordas otimizada
                    edges_current = canny_with_pool(current_resized, 50, 150)
                    edges_diff = subtract_with_pool(edges_current, ref_data['edges'])
                    
                    # Combinar detecções (operação vetorizada)
                    combined_diff = cv2.bitwise_or(thresh_diff, edges_diff)
                    difference_masks.append(combined_diff)
                    
                except Exception as e:
                    print(f"⚠️ Erro na comparação vetorizada: {e}")
                    similarities.append(0)
                    difference_masks.append(np.zeros_like(current_resized))
        
        # Encontrar melhor match usando NumPy
        if similarities:
            best_idx = np.argmax(similarities)
            best_similarity = similarities[best_idx]
            best_reference = reference_images[best_idx]
            best_diff_mask = difference_masks[best_idx]
        
        return best_similarity, best_diff_mask, best_reference
    
    def detect_defects_optimized(self, img_normal: np.ndarray, 
                               reference_images: List[Dict]) -> Tuple[bool, float, np.ndarray]:
        """
        Detecção de defeitos otimizada com todas as melhorias
        CORRIGIDO: Remove auto-aprovação por nomenclatura - TODAS as imagens analisadas
        """
        try:
            start_time = time.time()
            
            # Verificar se há imagens de referência
            if not reference_images:
                print("⚠️ Nenhuma imagem de referência disponível")
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # SEGURANÇA: Garantir que NUNCA há auto-aprovação por nomenclatura
            # Todas as imagens devem ser analisadas pelos algoritmos de detecção
            
            # Comparação vetorizada otimizada
            similarity, diff_mask, best_ref = self.vectorized_comparison(img_normal, reference_images)
            
            if diff_mask is None:
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # Aplicar máscara de bordas (vetorizada)
            if self.border_margin > 0:
                h, w = diff_mask.shape
                # Criar máscara usando slicing NumPy (muito rápido)
                mask_roi = np.ones((h, w), dtype=np.uint8) * 255
                m = self.border_margin
                
                # Operações vetorizadas para bordas
                mask_roi[:m, :] = 0      # Topo
                mask_roi[-m:, :] = 0     # Baixo  
                mask_roi[:, :m] = 0      # Esquerda
                mask_roi[:, -m:] = 0     # Direita
                
                # Aplicar máscara (operação vetorizada)
                diff_mask = cv2.bitwise_and(diff_mask, diff_mask, mask=mask_roi)
            
            # Calcular porcentagem usando NumPy (vetorizado)
            total_pixels = diff_mask.size
            defect_pixels = np.count_nonzero(diff_mask)
            defect_percentage = (defect_pixels / total_pixels) * 100
            
            # Determinar aprovação baseada APENAS na análise
            approved = defect_percentage < self.sensitivity
            
            # Status baseado na análise real
            status_marker = "✅ APROVADA" if approved else "❌ REPROVADA"
            
            # Registrar performance
            processing_time = time.time() - start_time
            print(f"{status_marker} | Diferença: {defect_percentage:.2f}% | "
                  f"Limiar: {self.sensitivity:.2f}% | Tempo: {processing_time:.3f}s | "
                  f"Similaridade: {similarity:.3f}")
            
            return approved, defect_percentage, diff_mask
            
        except Exception as e:
            print(f"❌ Erro na detecção otimizada: {e}")
            print(traceback.format_exc())
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def detect_defects_with_shape(self, img_normal: np.ndarray, img_shape: np.ndarray, 
                                reference_images: List[Dict]) -> Tuple[bool, float, np.ndarray]:
        """
        Detecção de defeitos usando imagem normal + shape/máscara
        """
        try:
            start_time = time.time()
            
            # Verificar se há imagens de referência
            if not reference_images:
                print("⚠️ Nenhuma imagem de referência disponível")
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # Redimensionar imagens para processamento otimizado
            normal_resized = resize_with_pool(img_normal, self.target_size)
            shape_resized = resize_with_pool(img_shape, self.target_size)
            
            # Converter para escala de cinza
            normal_gray = convert_color_with_pool(normal_resized, cv2.COLOR_BGR2GRAY)
            shape_gray = convert_color_with_pool(shape_resized, cv2.COLOR_BGR2GRAY)
            
            # Aplicar shape como máscara na imagem normal (foco nas áreas de interesse)
            # Shape branca = área de interesse, shape preta = ignorar
            _, shape_mask = cv2.threshold(shape_gray, 127, 255, cv2.THRESH_BINARY)
            
            # Aplicar máscara shape na imagem normal
            masked_normal = cv2.bitwise_and(normal_gray, normal_gray, mask=shape_mask)
            
            # Comparação vetorizada com referências usando imagem mascarada
            best_similarity, diff_mask, best_ref = self.vectorized_comparison_with_mask(
                masked_normal, reference_images, shape_mask
            )
            
            if diff_mask is None:
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # Aplicar máscara de bordas (vetorizada)
            if self.border_margin > 0:
                h, w = diff_mask.shape
                mask_roi = np.ones((h, w), dtype=np.uint8) * 255
                m = self.border_margin
                
                # Operações vetorizadas para bordas
                mask_roi[:m, :] = 0      # Topo
                mask_roi[-m:, :] = 0     # Baixo  
                mask_roi[:, :m] = 0      # Esquerda
                mask_roi[:, -m:] = 0     # Direita
                
                # Aplicar máscara (operação vetorizada)
                diff_mask = cv2.bitwise_and(diff_mask, diff_mask, mask=mask_roi)
            
            # Calcular porcentagem usando NumPy (vetorizado)
            # Considerar apenas pixels dentro da máscara shape
            masked_area = np.count_nonzero(shape_mask)
            if masked_area == 0:
                # Se não há área mascarada, usar imagem completa
                total_pixels = diff_mask.size
                defect_pixels = np.count_nonzero(diff_mask)
            else:
                # Contar defeitos apenas na área de interesse
                shape_diff = cv2.bitwise_and(diff_mask, diff_mask, mask=shape_mask)
                defect_pixels = np.count_nonzero(shape_diff)
                total_pixels = masked_area
            
            defect_percentage = (defect_pixels / total_pixels) * 100 if total_pixels > 0 else 0
            
            # Determinar aprovação baseada APENAS na análise
            approved = defect_percentage < self.sensitivity
            
            # Status baseado na análise real
            status_marker = "✅ APROVADA" if approved else "❌ REPROVADA"
            
            # Registrar performance
            processing_time = time.time() - start_time
            print(f"{status_marker} [COM SHAPE] | Diferença: {defect_percentage:.2f}% | "
                  f"Limiar: {self.sensitivity:.2f}% | Tempo: {processing_time:.3f}s | "
                  f"Similaridade: {best_similarity:.3f} | Área mascarada: {masked_area} px")
            
            return approved, defect_percentage, diff_mask
            
        except Exception as e:
            print(f"❌ Erro na detecção com shape: {e}")
            print(traceback.format_exc())
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def vectorized_comparison_with_mask(self, masked_img: np.ndarray, 
                                      reference_images: List[Dict],
                                      shape_mask: np.ndarray) -> Tuple[float, np.ndarray, Dict]:
        """Comparação vetorizada considerando máscara shape"""
        
        best_similarity = 0
        best_reference = None
        best_diff_mask = None
        
        # Aplicar máscara nas referências também
        masked_references = []
        
        for ref_data in reference_images:
            try:
                ref_gray = ref_data['gray']
                # Aplicar mesma máscara na referência
                masked_ref = cv2.bitwise_and(ref_gray, ref_gray, mask=shape_mask)
                masked_references.append({
                    **ref_data,
                    'masked_gray': masked_ref
                })
            except Exception as e:
                print(f"⚠️ Erro ao mascarar referência: {e}")
                continue
        
        similarities = []
        difference_masks = []
        
        with BufferContext(self.buffer_pool, self.target_size[1], self.target_size[0], 1) as temp_buffer:
            
            for ref_data in masked_references:
                try:
                    masked_ref = ref_data['masked_gray']
                    
                    # Template matching com área mascarada
                    result = cv2.matchTemplate(masked_img, masked_ref, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    similarities.append(max_val)
                    
                    # Diferença absoluta vetorizada
                    diff = subtract_with_pool(masked_img, masked_ref)
                    
                    # Threshold combinado com Canny
                    _, thresh_diff = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
                    
                    # Detecção de bordas considerando máscara
                    edges_current = cv2.bitwise_and(
                        canny_with_pool(masked_img, 50, 150),
                        shape_mask
                    )
                    edges_ref = cv2.bitwise_and(
                        canny_with_pool(masked_ref, 50, 150), 
                        shape_mask
                    )
                    edges_diff = subtract_with_pool(edges_current, edges_ref)
                    
                    # Combinar detecções
                    combined_diff = cv2.bitwise_or(thresh_diff, edges_diff)
                    difference_masks.append(combined_diff)
                    
                except Exception as e:
                    print(f"⚠️ Erro na comparação mascarada: {e}")
                    similarities.append(0)
                    difference_masks.append(np.zeros_like(masked_img))
        
        # Encontrar melhor match
        if similarities:
            best_idx = np.argmax(similarities)
            best_similarity = similarities[best_idx]
            best_reference = masked_references[best_idx]
            best_diff_mask = difference_masks[best_idx]
        
        return best_similarity, best_diff_mask, best_reference


class SistemaInspecaoOtimizado(QWidget):
    """Sistema de inspeção otimizado com interface responsiva"""
    
    # Signals para comunicação assíncrona
    processing_finished = pyqtSignal(bool, float, np.ndarray, str)
    reference_loading_progress = pyqtSignal(int)
    
    # Signal para exibição thread-safe de imagens
    display_images_signal = pyqtSignal(object, object)  # par, resultado
    # Signal para processamento de pares thread-safe
    par_processed_signal = pyqtSignal(bool, float, np.ndarray, dict)
    
    def __init__(self):
        super().__init__()
        
        # Verificar se otimizações estão disponíveis
        if not OPTIMIZATIONS_AVAILABLE:
            QMessageBox.critical(None, "Erro", 
                               "Módulos de otimização não encontrados!\n"
                               "Certifique-se que todos os arquivos estão no diretório:\n"
                               "- config_manager.py\n"
                               "- image_cache.py\n"
                               "- buffer_pool.py\n"
                               "- async_threading.py")
            sys.exit(1)
        
        # Inicializar componentes otimizados
        self.config_manager = ConfigurationManager()
        self.performance_monitor = PerformanceMonitor()
        self.image_processor = OptimizedImageProcessor(self.config_manager)
        
        # Gerenciador automático de diretórios
        self.dir_manager = AutoDirectoryManager()
        
        # Inicializar sistema assíncrono
        num_workers = get_setting('performance.num_threads', 4)
        self.task_manager = initialize_async_system(num_workers)
        
        # Dados do sistema
        self.processed_references = []
        self.current_images = []  # Imagens normais
        self.shape_images = []    # Imagens shape (máscaras)
        self.current_index = 0
        
        # Configurar interface
        self.setup_ui()
        self.setup_sliders()  # Configurar sliders antes das conexões
        self.setup_connections()
        
        # Inicializar indicadores de status
        self.inicializar_status_visual()
        
        # Carregar configuração
        self.load_configuration()
        
        print("🎯 Sistema de Inspeção Otimizado inicializado")
    
    def setup_ui(self):
        """Configura interface otimizada com design industrial moderno"""
        self.setWindowTitle("⚡ Sistema de Inspeção Visual - v3.0 Industrial")
        self.setGeometry(50, 50, 1800, 1000)
        self.setStyleSheet("""
            QWidget { 
                background-color: #0B0F12; 
                    color: #E6EEE9; 
                font-family: 'Segoe UI', 'Roboto', Arial, sans-serif;
                font-size: 12px;
            }
            QPushButton {
                background-color: #2E86AB; /* industrial steel/teal accent */
                color: #0B0F12;
                padding: 12px 20px;
                border: 2px solid #2E86AB;
                border-radius: 8px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #1F6F8B; /* darker teal */
                color: #E6EEE9;
                border: 2px solid #1F6F8B;
            }
            QPushButton:pressed {
                background-color: #13424C; /* pressed darker shade */
                color: #E6EEE9;
                border: 2px solid #13424C;
            }
            QPushButton:disabled {
                background-color: #10161A;
                color: #6b6f6f;
                border: 2px solid #222;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                border: 2px solid #2E86AB;
                border-radius: 10px;
                margin-top: 15px;
                padding-top: 15px;
                background-color: #10161A;
            }
            QGroupBox::title {
                color: #2E86AB;
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 5px 15px;
            }
            QTabWidget::pane {
                border: 2px solid #2E86AB;
                background-color: #10161A;
            }
            QTabBar::tab {
                background: #10161A;
                color: #E6EEE9;
                padding: 10px 20px;
                margin-right: 2px;
                border: 2px solid #2E86AB;
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }
            QTabBar::tab:selected {
                background-color: #2E86AB;
                color: #0B0F12;
                font-weight: bold;
            }
            QTabBar::tab:hover {
                background-color: #FF006E;
                color: #E6EEE9;
            }
        """)
        
        # Layout principal com abas
        main_layout = QVBoxLayout()
        
        # Título
        title_label = QLabel("⚡ SISTEMA DE INSPEÇÃO VISUAL - v3.0 INDUSTRIAL")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("""
            color: #2E86AB; 
            padding: 15px;
            border-bottom: 3px solid #2E86AB;
            margin-bottom: 10px;
        """)
        
        main_layout.addWidget(title_label)
        
        # Abas principais
        self.tab_widget = QTabWidget()
        
        # Aba 1: Inspeção
        self.setup_inspection_tab()
        
        main_layout.addWidget(self.tab_widget)
        self.setLayout(main_layout)
    
    def setup_inspection_tab(self):
        """Configura aba de inspeção"""
        inspection_widget = QWidget()
        layout = QHBoxLayout()
        
        # Painel de visualização (esquerda - 70%)
        display_layout = QVBoxLayout()
        
        # Labels para imagens lado a lado
        images_layout = QHBoxLayout()
        
        self.label_img_normal = QLabel("Imagem Normal")
        self.label_img_mask = QLabel("Máscara de Defeitos")
        
        for label in [self.label_img_normal, self.label_img_mask]:
            label.setFixedSize(800, 600)  # Aumentado de 640x480 para 800x600
            label.setStyleSheet("""
                border: 3px solid #2E86AB; 
                background-color: #0B0F12;
                border-radius: 10px;
            """)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            images_layout.addWidget(label)
        
        display_layout.addLayout(images_layout)
        
        # Status do Sistema - RESULTADO DE INSPEÇÃO
        status_group = QGroupBox("� RESULTADO DE INSPEÇÃO")
        status_group.setStyleSheet("""
            QGroupBox {
                border: 3px solid #2E86AB;
                border-radius: 10px;
                margin-top: 15px;
                padding-top: 20px;
                background-color: #10161A;
                color: #2E86AB;
                font-size: 16px;
                font-weight: bold;
                font-family: 'Arial', sans-serif;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 8px 15px;
                background-color: #2E86AB;
                border: 2px solid #FFFFFF;
                border-radius: 8px;
                color: #000000;
                font-weight: bold;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
        """)
        
        status_layout = QVBoxLayout()
        status_layout.setSpacing(8)
        status_layout.setContentsMargins(15, 15, 15, 15)
        
        self.label_status = QLabel("✅ SISTEMA PRONTO - AGUARDANDO PROCESSAMENTO")
        self.label_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_status.setStyleSheet("""
            color: #FFFFFF; 
            font-weight: bold; 
            font-size: 18px;
            font-family: 'Arial', sans-serif;
            padding: 15px;
            background-color: #10161A;
            border-radius: 8px;
            border: 3px solid #06FFA5;
            text-transform: uppercase;
            letter-spacing: 1px;
        """)
        self.label_status.setMinimumHeight(50)
        self.label_status.setMaximumHeight(50)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 3px solid #06FFA5;
                border-radius: 8px;
                text-align: center;
                background-color: #10161A;
                color: #FFFFFF;
                font-weight: bold;
                font-size: 14px;
                font-family: 'Arial', sans-serif;
                min-height: 30px;
                max-height: 30px;
                padding: 3px;
            }
            QProgressBar::chunk {
                background-color: #2E86AB;
                border-radius: 5px;
                margin: 1px;
            }
        """)
        
        # Adicionar componentes ao layout de status
        status_layout.addWidget(self.label_status)
        status_layout.addWidget(self.progress_bar)
        status_group.setLayout(status_layout)
        
        # Adicionar status group ao layout da esquerda - VISÍVEL
        display_layout.addWidget(status_group)
        
        # ===================== PAINEL DE CONTROLES (DIREITA - 30%) =====================
        control_layout = QVBoxLayout()
        control_layout.setSpacing(10)
        control_layout.setContentsMargins(10, 10, 10, 10)
        
        # Grupo de produção
        production_group = QGroupBox("📊 RELATÓRIO DE PRODUÇÃO")
        production_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: #FFFFFF;
                border: 3px solid #06FFA5;
                border-radius: 10px;
                background-color: #10161A;
                padding: 20px;
                margin-top: 10px;
                margin-bottom: 10px;
                font-family: 'Arial', sans-serif;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 8px 15px;
                background-color: #06FFA5;
                border: 2px solid #FFFFFF;
                border-radius: 8px;
                color: #000000;
                font-weight: bold;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
        """)
        
        production_layout = QVBoxLayout()
        production_layout.setSpacing(10)
        
        # Contadores de produção verticais - MELHOR LEGIBILIDADE
        self.label_total_mancais = QLabel("📦 TOTAL: 0")
        self.label_aprovados = QLabel("✅ APROVADOS: 0") 
        self.label_reprovados = QLabel("❌ REPROVADOS: 0")
        
        counter_style = """
            padding: 15px; 
            border: 3px solid {color}; 
            border-radius: 8px; 
            background-color: #10161A;
            color: #FFFFFF;
            font-size: 18px;
            font-weight: bold;
            font-family: 'Arial', sans-serif;
            min-height: 25px;
            text-align: center;
            text-transform: uppercase;
            letter-spacing: 1px;
        """
        
        self.label_total_mancais.setStyleSheet(counter_style.format(color="#2E86AB"))
        self.label_aprovados.setStyleSheet(counter_style.format(color="#06FFA5"))
        self.label_reprovados.setStyleSheet(counter_style.format(color="#FF3131"))
        
        production_layout.addWidget(self.label_total_mancais)
        production_layout.addWidget(self.label_aprovados)
        production_layout.addWidget(self.label_reprovados)
        
        production_group.setLayout(production_layout)
        control_layout.addWidget(production_group)
        
        # Botões de controle
        buttons_group = QGroupBox("🎛️ Controles do Sistema")
        buttons_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #E6EEE9;
                border: 2px solid #2E86AB;
                border-radius: 8px;
                background-color: #10161A;
                padding: 15px;
                margin-top: 10px;
                margin-bottom: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 5px 10px;
                background-color: #10161A;
                border: 1px solid #2E86AB;
                border-radius: 5px;
                color: #2E86AB;
            }
        """)
        
        buttons_layout = QVBoxLayout()
        buttons_layout.setSpacing(15)
        
        self.btn_refresh_dirs = QPushButton("🔄 Atualizar Diretórios")
        self.btn_iniciar = QPushButton("▶️ Iniciar Inspeção")
        
        button_style = """
            QPushButton {
                background-color: #2E86AB;
                color: #000000;
                font-size: 16px;
                font-weight: bold;
                font-family: 'Arial', sans-serif;
                border: 3px solid #FFFFFF;
                border-radius: 10px;
                padding: 15px;
                min-height: 25px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background-color: #06FFA5;
                border-color: #FFFFFF;
                color: #000000;
            }
            QPushButton:pressed {
                background-color: #0077BE;
                border-color: #FFFFFF;
                color: #FFFFFF;
            }
        """
        
        self.btn_refresh_dirs.setStyleSheet(button_style)
        self.btn_iniciar.setStyleSheet(button_style)
        
        buttons_layout.addWidget(self.btn_refresh_dirs)
        buttons_layout.addWidget(self.btn_iniciar)
        
        buttons_group.setLayout(buttons_layout)
        control_layout.addWidget(buttons_group)
        
        # Grupo de Configurações de Sensibilidade
        config_group = QGroupBox("⚙️ Configurações de Detecção")
        config_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #E6EEE9;
                border: 2px solid #2E86AB; /* unify to teal accent */
                border-radius: 8px;
                background-color: #10161A; /* darker panel */
                padding: 15px;
                margin-top: 10px;
                margin-bottom: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 5px 10px;
                background-color: #10161A;
                border: 1px solid #2E86AB;
                border-radius: 5px;
                color: #2E86AB; /* accent for group title */
            }
        """)
        
        config_layout = QVBoxLayout()
        config_layout.setSpacing(15)
        
        # Slider de Sensibilidade
        self.slider_sensibilidade = QSlider(Qt.Orientation.Horizontal)
        self.slider_sensibilidade.setMinimum(10)
        self.slider_sensibilidade.setMaximum(500)
        self.slider_sensibilidade.setValue(130)  # 1.3% default
        self.slider_sensibilidade.setEnabled(True)  # Garantir que está habilitado
        self.label_sensibilidade = QLabel("SENSIBILIDADE: 1.30%")
        
        slider_style = """
            QSlider::groove:horizontal {
                border: 2px solid #2E86AB;
                height: 8px;
                background: #0B0F12;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #2E86AB;
                border: 2px solid #2E86AB;
                width: 20px;
                margin: -6px 0;
                border-radius: 10px;
            }
            QSlider::handle:horizontal:hover {
                background: #06FFA5;
                border: 2px solid #06FFA5;
            }
        """
        
        label_style = """
            color: #FFFFFF;
            font-size: 16px;
            font-weight: bold;
            font-family: 'Arial', sans-serif;
            padding: 12px;
            background-color: #10161A;
            border: 3px solid #2E86AB;
            border-radius: 8px;
            text-align: center;
            text-transform: uppercase;
            letter-spacing: 1px;
        """
        
        self.slider_sensibilidade.setStyleSheet(slider_style)
        self.label_sensibilidade.setStyleSheet(label_style)
        
        config_layout.addWidget(self.label_sensibilidade)
        config_layout.addWidget(self.slider_sensibilidade)
        
        # Slider de Margem
        self.slider_margem = QSlider(Qt.Orientation.Horizontal)
        self.slider_margem.setMinimum(0)
        self.slider_margem.setMaximum(100)
        self.slider_margem.setValue(15)  # 15% default
        self.label_margem = QLabel("MARGEM DE BORDAS: 15%")
        
        self.slider_margem.setStyleSheet(slider_style)
        self.label_margem.setStyleSheet(label_style)
        
        config_layout.addWidget(self.label_margem)
        config_layout.addWidget(self.slider_margem)
        
        config_group.setLayout(config_layout)
        control_layout.addWidget(config_group)
        
        # Grupo de Cache e Performance
        cache_group = QGroupBox("⚡ Cache & Performance")
        cache_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #E6EEE9;
                border: 2px solid #8B5FBF;
                border-radius: 8px;
                background-color: #10161A;
                padding: 15px;
                margin-top: 10px;
                margin-bottom: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 5px 10px;
                background-color: #10161A;
                border: 1px solid #8B5FBF;
                border-radius: 5px;
                color: #8B5FBF;
            }
        """)
        
        cache_layout = QVBoxLayout()
        cache_layout.setSpacing(10)
        
        cache_button_style = """
            QPushButton {
                background-color: #8B5FBF;
                color: #E6EEE9;
                font-size: 12px;
                font-weight: bold;
                border: 1px solid #E6EEE9;
                border-radius: 6px;
                padding: 8px;
                min-height: 15px;
            }
            QPushButton:hover {
                background-color: #06FFA5;
                color: #0B0F12;
                border-color: #06FFA5;
            }
        """
        
        self.btn_clear_cache = QPushButton("🗑️ Limpar Cache")
        self.btn_optimize_cache = QPushButton("🔧 Otimizar Cache")
        self.btn_preload_refs = QPushButton("⚡ Pré-carregar Refs")
        self.btn_buffer_stats = QPushButton("📊 Stats Buffers")
        
        for btn in [self.btn_clear_cache, self.btn_optimize_cache, 
                   self.btn_preload_refs, self.btn_buffer_stats]:
            btn.setStyleSheet(cache_button_style)
            cache_layout.addWidget(btn)
        
        cache_group.setLayout(cache_layout)
        control_layout.addWidget(cache_group)
        
        # Grupo de Configurações Avançadas
        advanced_group = QGroupBox("🔧 Configurações Avançadas")
        advanced_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #E6EEE9;
                border: 2px solid #FF6B6B;
                border-radius: 8px;
                background-color: #10161A;
                padding: 15px;
                margin-top: 10px;
                margin-bottom: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 5px 10px;
                background-color: #10161A;
                border: 1px solid #FF6B6B;
                border-radius: 5px;
                color: #FF6B6B;
            }
        """)
        
        advanced_layout = QVBoxLayout()
        advanced_layout.setSpacing(10)
        
        spinbox_style = """
            QSpinBox {
                background-color: #0B0F12;
                color: #E6EEE9;
                border: 2px solid #FF006E;
                border-radius: 4px;
                padding: 4px;
                font-size: 12px;
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: #FF006E;
                border: none;
            }
        """
        
        # Cache Size
        cache_size_layout = QHBoxLayout()
        cache_size_label = QLabel("Cache:")
        cache_size_label.setStyleSheet("color: #E6EEE9; font-size: 12px;")
        self.cache_size_spin = QSpinBox()
        self.cache_size_spin.setMinimum(10)
        self.cache_size_spin.setMaximum(1000)
        self.cache_size_spin.setValue(100)
        self.cache_size_spin.setStyleSheet(spinbox_style)
        cache_size_layout.addWidget(cache_size_label)
        cache_size_layout.addWidget(self.cache_size_spin)
        
        # Thread Count
        thread_layout = QHBoxLayout()
        thread_label = QLabel("Threads:")
        thread_label.setStyleSheet("color: #E6EEE9; font-size: 12px;")
        self.thread_count_spin = QSpinBox()
        self.thread_count_spin.setMinimum(1)
        self.thread_count_spin.setMaximum(16)
        self.thread_count_spin.setValue(4)
        self.thread_count_spin.setStyleSheet(spinbox_style)
        thread_layout.addWidget(thread_label)
        thread_layout.addWidget(self.thread_count_spin)
        
        # Buffer Size
        buffer_layout = QHBoxLayout()
        buffer_label = QLabel("Buffer:")
        buffer_label.setStyleSheet("color: #E6EEE9; font-size: 12px;")
        self.buffer_size_spin = QSpinBox()
        self.buffer_size_spin.setMinimum(5)
        self.buffer_size_spin.setMaximum(50)
        self.buffer_size_spin.setValue(10)
        self.buffer_size_spin.setStyleSheet(spinbox_style)
        buffer_layout.addWidget(buffer_label)
        buffer_layout.addWidget(self.buffer_size_spin)
        
        advanced_layout.addLayout(cache_size_layout)
        advanced_layout.addLayout(thread_layout)
        advanced_layout.addLayout(buffer_layout)
        
        # Botões de configuração
        config_button_style = """
            QPushButton {
                background-color: #FF006E;
                color: #E6EEE9;
                font-size: 11px;
                font-weight: bold;
                border: none;
                border-radius: 6px;
                padding: 6px;
                min-height: 12px;
            }
            QPushButton:hover {
                background-color: #06FFA5;
                color: #0B0F12;
            }
        """
        
        self.btn_save_settings = QPushButton("💾 Salvar Config")
        self.btn_reset_settings = QPushButton("🔄 Restaurar")
        self.btn_backup_config = QPushButton("💾 Backup")
        
        for btn in [self.btn_save_settings, self.btn_reset_settings, self.btn_backup_config]:
            btn.setStyleSheet(config_button_style)
            advanced_layout.addWidget(btn)
        
        advanced_group.setLayout(advanced_layout)
        control_layout.addWidget(advanced_group)
        
        # Criar scroll area para o painel de controles
        scroll_area = QScrollArea()
        scroll_widget = QWidget()
        scroll_widget.setLayout(control_layout)
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(400)
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #0B0F12;
            }
            QScrollBar:vertical {
                background-color: #10161A;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background-color: #2E86AB;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #06FFA5;
            }
        """)
        
        # Adicionar ao layout principal
        layout.addLayout(display_layout, 3)  # 70%
        layout.addWidget(scroll_area, 1)     # 30%
        
        # Labels ocultos para manter funcionalidade backend
        self.label_pasta_normal = QLabel("Normal: Detectando...")
        self.label_pasta_shape = QLabel("Shape: Detectando...")
        self.label_pasta_referencia = QLabel("Referencia: Detectando...")
        
        # Manter labels ocultos (não adicionar ao layout)
        for label in [self.label_pasta_normal, self.label_pasta_shape, self.label_pasta_referencia]:
            label.hide()
        
        # Configurar widget da aba
        inspection_widget.setLayout(layout)
        self.tab_widget.addTab(inspection_widget, "🎯 Inspeção Visual")
        
        # Adicionar aba de resultados
        self.setup_results_tab()
        
        # Adicionar aba de performance
        self.setup_performance_tab()
        
        # Conectar sinais dos botões
        self.btn_refresh_dirs.clicked.connect(self.refresh_directories)
        self.btn_iniciar.clicked.connect(self.iniciar_simulacao_par_a_par)
        
        # Inicializar contadores
        self.total_mancais = 0
        self.total_aprovados = 0
        self.total_reprovados = 0
        
        # Timer para atualizar performance automaticamente
        self.performance_timer = QTimer()
        # Timer de performance (método removido)
        # self.performance_timer.timeout.connect(self.refresh_performance_stats)
        self.performance_timer.start(5000)  # Atualizar a cada 5 segundos
        
        # Inicializar display de performance
        # Iniciar atualização automática de performance (método removido)
        # QTimer.singleShot(1000, self.refresh_performance_stats)
    
    def setup_results_tab(self):
        """Configura aba de resultados detalhados"""
        results_widget = QWidget()
        layout = QVBoxLayout()
        
        # Título da aba
        title_label = QLabel("📊 RESULTADOS DETALHADOS")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            color: #2E86AB;
            padding: 10px;
            background-color: #10161A;
            border: 2px solid #2E86AB;
            border-radius: 8px;
            margin: 10px;
        """)
        layout.addWidget(title_label)
        
        # Tabela de resultados
        self.tabela_resultados = QTableWidget()
        self.tabela_resultados.setColumnCount(5)
        self.tabela_resultados.setHorizontalHeaderLabels([
            "Timestamp", "Imagem", "Resultado", "Diferença %", "Tempo (s)"
        ])
        
        self.tabela_resultados.setStyleSheet("""
            QTableWidget {
                background-color: #0B0F12;
                color: #E6EEE9;
                border: 2px solid #2E86AB;
                border-radius: 8px;
                gridline-color: #10161A;
                font-size: 12px;
            }
            QTableWidget::item {
                padding: 8px;
                border-bottom: 1px solid #10161A;
            }
            QTableWidget::item:selected {
                background-color: #2E86AB;
                color: #0B0F12;
            }
            QHeaderView::section {
                background-color: #10161A;
                color: #2E86AB;
                font-weight: bold;
                border: 1px solid #2E86AB;
                padding: 8px;
            }
        """)
        
        # Configurar largura das colunas
        self.tabela_resultados.setColumnWidth(0, 150)  # Timestamp
        self.tabela_resultados.setColumnWidth(1, 300)  # Imagem
        self.tabela_resultados.setColumnWidth(2, 120)  # Resultado
        self.tabela_resultados.setColumnWidth(3, 100)  # Diferença
        self.tabela_resultados.setColumnWidth(4, 80)   # Tempo
        
        layout.addWidget(self.tabela_resultados)
        
        # Botões de controle da tabela
        buttons_layout = QHBoxLayout()
        
        btn_export = QPushButton("📤 Exportar CSV")
        btn_clear_table = QPushButton("🗑️ Limpar Tabela")
        btn_filter = QPushButton("🔍 Filtros")
        
        button_style = """
            QPushButton {
                background-color: #2E86AB;
                color: #0B0F12;
                font-size: 14px;
                font-weight: bold;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #06FFA5;
            }
        """
        
        for btn in [btn_export, btn_clear_table, btn_filter]:
            btn.setStyleSheet(button_style)
            buttons_layout.addWidget(btn)
        
        buttons_layout.addStretch()
        layout.addLayout(buttons_layout)
        
        # Conectar botões
        # btn_filter.clicked.connect(self.show_filter_dialog)  # Método removido
        
        results_widget.setLayout(layout)
        self.tab_widget.addTab(results_widget, "📊 Resultados")
    
    def setup_performance_tab(self):
        """Configura aba de performance e monitoramento"""
        performance_widget = QWidget()
        layout = QVBoxLayout()
        
        # Título da aba
        title_label = QLabel("⚡ PERFORMANCE & MONITORAMENTO")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            color: #2E86AB;
            padding: 10px;
                background-color: #10161A;
            border: 2px solid #2E86AB;
            border-radius: 8px;
            margin: 10px;
        """)
        layout.addWidget(title_label)
        
        # Display de performance em tempo real
        self.performance_display = QTextEdit()
        self.performance_display.setReadOnly(True)
        self.performance_display.setMaximumHeight(400)
        self.performance_display.setStyleSheet("""
            QTextEdit {
                background-color: #0B0F12;
                color: #E6EEE9;
                border: 2px solid #2E86AB;
                border-radius: 8px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 11px;
                padding: 10px;
            }
        """)
        layout.addWidget(self.performance_display)
        
        # Resumo de performance
        summary_label = QLabel("📈 Resumo de Performance")
        summary_label.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #1F6F8B;
            padding: 10px;
            background-color: #10161A;
            border: 2px solid #1F6F8B;
            border-radius: 8px;
            margin-top: 10px;
        """)
        layout.addWidget(summary_label)
        
        self.performance_summary = QTextEdit()
        self.performance_summary.setReadOnly(True)
        self.performance_summary.setMaximumHeight(200)
        self.performance_summary.setStyleSheet("""
            QTextEdit {
                background-color: #0B0F12;
                color: #E6EEE9;
                border: 2px solid #1F6F8B;
                border-radius: 8px;
                font-size: 12px;
                padding: 10px;
            }
        """)
        layout.addWidget(self.performance_summary)
        
        # Botões de controle de performance
        perf_buttons_layout = QHBoxLayout()
        
        btn_refresh_stats = QPushButton("🔄 Atualizar Stats")
        btn_reset_stats = QPushButton("🗑️ Reset Stats")
        btn_export_perf = QPushButton("📤 Exportar Performance")
        
        perf_button_style = """
            QPushButton {
                background-color: #1F6F8B;
                color: #E6EEE9;
                font-size: 14px;
                font-weight: bold;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #06FFA5;
                color: #0B0F12;
            }
        """
        
        for btn in [btn_refresh_stats, btn_reset_stats, btn_export_perf]:
            btn.setStyleSheet(perf_button_style)
            perf_buttons_layout.addWidget(btn)
        
        perf_buttons_layout.addStretch()
        layout.addLayout(perf_buttons_layout)
        
        # Conectar botões de performance (métodos removidos)
        # btn_refresh_stats.clicked.connect(self.refresh_performance_stats)
        # btn_reset_stats.clicked.connect(self.reset_performance_stats)
        # btn_export_perf.clicked.connect(self.export_performance_data)
        
        performance_widget.setLayout(layout)
        self.tab_widget.addTab(performance_widget, "⚡ Performance")
        
    def setup_sliders(self):
        """Configura sliders (mantido para compatibilidade)"""
        # Sensibilidade
        # Nota: Evitar recriar widgets já adicionados na UI (evita sliders duplicados)
        if not hasattr(self, 'slider_sensibilidade'):
            self.slider_sensibilidade = QSlider(Qt.Orientation.Horizontal)
        self.slider_sensibilidade.setMinimum(10)
        self.slider_sensibilidade.setMaximum(500)
        # Se já existe um label (criado no setup_ui), apenas atualize o texto
        if not hasattr(self, 'label_sensibilidade'):
            self.label_sensibilidade = QLabel("Sensibilidade: 3.66%")
        
        # Margem de bordas  
        if not hasattr(self, 'slider_margem'):
            self.slider_margem = QSlider(Qt.Orientation.Horizontal)
        self.slider_margem.setMinimum(0)
        self.slider_margem.setMaximum(100)
        if not hasattr(self, 'label_margem'):
            self.label_margem = QLabel("Margem de Bordas: 50px")
        
        # Tabela de resultados
        self.tabela_resultados = QTableWidget()
        self.tabela_resultados.setColumnCount(4)
        self.tabela_resultados.setHorizontalHeaderLabels([
            "Imagem", "Resultado", "Diferença %", "Tempo (s)"
        ])
        
        # Performance display (mantido para compatibilidade)
        self.performance_display = QTextEdit()
        self.performance_display.setReadOnly(True)
        self.performance_display.setMaximumHeight(300)
        
        # Botões de otimização (mantidos para compatibilidade)
        self.btn_clear_cache = QPushButton("🗑️ Limpar Cache")
        self.btn_optimize_cache = QPushButton("🔧 Otimizar Cache")
        self.btn_preload_refs = QPushButton("⚡ Pré-carregar Referências")
        self.btn_clear_buffers = QPushButton("🗑️ Limpar Buffer Pool")
        self.btn_buffer_stats = QPushButton("📊 Estatísticas Buffers")
        
        # Performance summary (mantido para compatibilidade)
        self.performance_summary = QTextEdit()
        self.performance_summary.setReadOnly(True)
        self.performance_summary.setMaximumHeight(200)
        
        # Componente adicional para compatibilidade
        self.cache_size_spin = QSpinBox()
        self.cache_size_spin.setMinimum(10)
        self.cache_size_spin.setMaximum(1000)
        self.cache_size_spin.setValue(100)
        
        self.thread_count_spin = QSpinBox()
        self.thread_count_spin.setMinimum(1)
        self.thread_count_spin.setMaximum(16)
        self.thread_count_spin.setValue(4)
        
        self.buffer_size_spin = QSpinBox()
        self.buffer_size_spin.setMinimum(5)
        self.buffer_size_spin.setMaximum(50)
        self.buffer_size_spin.setValue(10)
        
        # Botões de configuração (mantidos para compatibilidade)
        self.btn_save_settings = QPushButton("💾 Salvar Configurações")
        self.btn_reset_settings = QPushButton("🔄 Restaurar Padrões")
        self.btn_backup_config = QPushButton("💾 Criar Backup")
        
        # Status de configuração (mantido para compatibilidade)
        self.config_status = QLabel("Configurações carregadas com sucesso")
    
    def setup_connections(self):
        """Configura conexões de sinais"""
        # Botões principais
        self.btn_refresh_dirs.clicked.connect(self.refresh_directories)
        self.btn_iniciar.clicked.connect(self.iniciar_simulacao_par_a_par)
        
        # Sliders de configuração
        self.slider_sensibilidade.valueChanged.connect(self.atualizar_sensibilidade)
        # self.slider_margem.valueChanged.connect(self.atualizar_margem)  # Método removido
        
        # Botões de cache (métodos removidos)
        # self.btn_clear_cache.clicked.connect(self.clear_cache)
        # self.btn_optimize_cache.clicked.connect(self.optimize_cache)
        # self.btn_preload_refs.clicked.connect(self.preload_references)
        # self.btn_buffer_stats.clicked.connect(self.show_buffer_stats)
        
        # Botões de configuração (métodos removidos)
        # self.btn_save_settings.clicked.connect(self.save_settings)
        # self.btn_reset_settings.clicked.connect(self.reset_settings)
        # self.btn_backup_config.clicked.connect(self.backup_config)
        
        # Spinboxes (métodos removidos)
        # self.cache_size_spin.valueChanged.connect(self.update_cache_size)
        # self.thread_count_spin.valueChanged.connect(self.update_thread_count)
        # self.buffer_size_spin.valueChanged.connect(self.update_buffer_size)
        
        # Sinais de processamento
        self.processing_finished.connect(self.on_processing_finished)
        self.display_images_signal.connect(self.display_images_thread_safe)
        self.par_processed_signal.connect(self.on_par_processed)
        
        # Task manager signals
        self.task_manager.task_finished.connect(self.on_task_finished)
        self.task_manager.task_error.connect(self.on_task_error)
        
        # Sincronizar valores iniciais dos sliders
        self.sync_slider_values()
    
    def sync_slider_values(self):
        """Sincroniza os valores dos sliders com o processador de imagem"""
        # Sincronizar sensibilidade
        current_sensitivity = int(self.image_processor.sensitivity * 100)
        self.slider_sensibilidade.setValue(current_sensitivity)
        self.label_sensibilidade.setText(f"SENSIBILIDADE: {self.image_processor.sensitivity:.2f}%")
        
        # Sincronizar margem
        self.slider_margem.setValue(self.image_processor.border_margin)
        self.label_margem.setText(f"MARGEM DE BORDAS: {self.image_processor.border_margin}%")
        
        print(f"🔄 Sliders sincronizados - Sens: {self.image_processor.sensitivity:.2f}%, Margem: {self.image_processor.border_margin}%")
    
    def load_configuration(self):
        """Carrega configuração inicial"""
        config = get_config()
        
        # Configurar sliders
        sensitivity = config.get('sensibilidade', 3.66)
        self.slider_sensibilidade.setValue(int(sensitivity * 100))
        self.label_sensibilidade.setText(f"Sensibilidade: {sensitivity:.2f}%")
        
        margin = config.get('margem_bordas', 50)
        self.slider_margem.setValue(margin)
        self.label_margem.setText(f"Margem de Bordas: {margin}px")
        
        # Atualizar processador
        self.image_processor.sensitivity = sensitivity
        self.image_processor.border_margin = margin
        
        # Detectar e atualizar diretórios automaticamente
        self.refresh_directories()
        
        self.label_status.setText("✅ Configuração carregada - Sistema otimizado ativo")
    
    def refresh_directories(self):
        """Atualiza detecção automática de diretórios"""
        try:
            # Redetectar diretórios
            self.dir_manager = AutoDirectoryManager()
            status = self.dir_manager.get_status_summary()
            
            # Atualizar labels de status
            self.update_directory_status(status)
            
            # Carregar imagens automaticamente
            self.load_images_from_directories()
            
            # Auto-inicializar referências se disponíveis
            if status['reference']['exists']:
                self.auto_preprocess_references()
            
            print("🔄 Diretórios atualizados automaticamente")
            
        except Exception as e:
            print(f"⚠️ Erro ao atualizar diretórios: {e}")
    
    def update_directory_status(self, status: Dict[str, Any]):
        """Atualiza labels de status dos diretórios"""
        
        # Status Normal
        if status['normal']['exists']:
            self.label_pasta_normal.setText(
                f"✅ Normal: {status['normal']['count']} imagens\n"
                f"📁 {Path(status['normal']['path']).name}"
            )
            self.label_pasta_normal.setStyleSheet(
                "padding: 8px; border: 1px solid #28a745; border-radius: 4px; "
                "background-color: #1e3d2f; color: #28a745;"
            )
        else:
            self.label_pasta_normal.setText("❌ Normal: Pasta não encontrada")
            self.label_pasta_normal.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
        
        # Status Shape  
        if status['shape']['exists']:
            self.label_pasta_shape.setText(
                f"✅ Shape: {status['shape']['count']} imagens\n"
                f"📁 {Path(status['shape']['path']).name}"
            )
            self.label_pasta_shape.setStyleSheet(
                "padding: 8px; border: 1px solid #17a2b8; border-radius: 4px; "
                "background-color: #1e3a3d; color: #17a2b8;"
            )
        else:
            self.label_pasta_shape.setText("❌ Shape: Pasta não encontrada")
            self.label_pasta_shape.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
        
        # Status Referência
        if status['reference']['exists']:
            self.label_pasta_referencia.setText(
                f"✅ Referência: {status['reference']['count']} imagens\n"
                f"📁 {Path(status['reference']['path']).name}"
            )
            self.label_pasta_referencia.setStyleSheet(
                "padding: 8px; border: 1px solid #ffc107; border-radius: 4px; "
                "background-color: #3d3a1e; color: #ffc107;"
            )
        else:
            self.label_pasta_referencia.setText("❌ Referência: Pasta não encontrada")
            self.label_pasta_referencia.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
    
    def load_images_from_directories(self):
        """Carrega imagens automaticamente dos diretórios detectados"""
        status = self.dir_manager.get_status_summary()
        
        # Carregar imagens normais
        if status['normal']['exists']:
            normal_dir = Path(status['normal']['path'])
            self.current_images = []
            
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                self.current_images.extend(normal_dir.glob(ext))
                self.current_images.extend(normal_dir.glob(ext.upper()))
            
            print(f"📸 {len(self.current_images)} imagens normais carregadas")
        
        # Carregar imagens shape (máscaras)
        if status['shape']['exists']:
            shape_dir = Path(status['shape']['path'])
            self.shape_images = []
            
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                self.shape_images.extend(shape_dir.glob(ext))
                self.shape_images.extend(shape_dir.glob(ext.upper()))
            
            print(f"🎭 {len(self.shape_images)} imagens shape carregadas")
        
        # Configurar navegação se há imagens
        if self.current_images:
            self.current_index = 0
            self.exibir_imagem_atual()
            # Status atualizado automaticamente via indicadores coloridos
        
        # Verificar se sistema está pronto
        normal_ready = status['normal']['exists'] and status['normal']['count'] > 0
        shape_ready = status['shape']['exists'] and status['shape']['count'] > 0
        ref_ready = status['reference']['exists'] and status['reference']['count'] > 0
        
        self.btn_iniciar.setEnabled(normal_ready and ref_ready)
        
        # Atualizar status baseado na disponibilidade
        if normal_ready and ref_ready:
            if shape_ready:
                self.label_status.setText("🎯 Sistema COMPLETO pronto! (Normal + Shape + Referência)")
            else:
                self.label_status.setText("🎯 Sistema pronto para processamento! (sem máscaras shape)")
        elif not ref_ready:
            self.label_status.setText("⚠️ Pasta de referência não encontrada")
        elif not normal_ready:
            self.label_status.setText("⚠️ Pasta normal não encontrada")
    
    def auto_preprocess_references(self):
        """
        Pré-processa automaticamente as referências da pasta 'Imagens Shape Aprovadas'
        Estas são consideradas imagens 100% perfeitas (padrão ouro)
        """
        # FORÇAR SEMPRE A USAR A PASTA DE IMAGENS APROVADAS
        pasta_aprovadas = Path("Imagens Shape Aprovadas")
        
        if not pasta_aprovadas.exists():
            self.label_status.setText("❌ Pasta 'Imagens Shape Aprovadas' não encontrada!")
            return
        
        # Verificar se tem imagens na pasta aprovadas
        extensoes = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        imagens_aprovadas = []
        for ext in extensoes:
            imagens_aprovadas.extend(pasta_aprovadas.glob(ext))
        
        if not imagens_aprovadas:
            self.label_status.setText("❌ Nenhuma imagem encontrada na pasta 'Imagens Shape Aprovadas'!")
            return
            
        print(f"🎯 Carregando {len(imagens_aprovadas)} referências APROVADAS (100% perfeitas)")
        
        def progress_callback(progress):
            self.reference_loading_progress.emit(progress)
            
        def on_success(processed_refs):
            self.processed_references = processed_refs
            self.reference_loading_progress.emit(100)
            self.label_status.setText(
                f"✅ {len(processed_refs)} referências APROVADAS carregadas (padrão 100%)"
            )
            print(f"✅ Referências aprovadas prontas: {len(processed_refs)} imagens padrão ouro")
            
        def on_error(error):
            self.label_status.setText(f"❌ Erro no pré-processamento das aprovadas: {str(error)}")
            print(f"❌ Erro ao carregar referências aprovadas: {error}")
        
        # Submeter tarefa assíncrona - SEMPRE usar pasta aprovadas
        submit_async_task(
            self.image_processor.preprocess_reference_images,
            str(pasta_aprovadas),  # FORÇAR pasta aprovadas
            progress_callback,
            priority=WorkerPriority.HIGH,
            callback=on_success,
            error_callback=on_error
        )
    
    def iniciar_simulacao_par_a_par(self):
        """Inicia simulação par a par como no sistema original"""
        self.btn_iniciar.setEnabled(False)
        self.btn_iniciar.setText("🎭 Simulando Par a Par...")
        self.tabela_resultados.setRowCount(0)
        
        # Criar pares de imagem normal + shape
        pares_simulacao = self.criar_pares_simulacao()
        
        if not pares_simulacao:
            QMessageBox.warning(self, "Erro", "Não foi possível criar pares normal+shape para simulação.")
            self.btn_iniciar.setEnabled(True) 
            self.btn_iniciar.setText("🚀 Iniciar Simulação Par a Par")
            return
        
        # Configurar simulação
        self.pares_simulacao = pares_simulacao
        self.indice_simulacao = 0
        self.total_simulacao = len(pares_simulacao)
        
        # Resetar contadores de produção
        self.total_mancais = 0
        self.total_aprovados = 0
        self.total_reprovados = 0
        self.label_total_mancais.setText("📦 Total de Mancais: 0")
        self.label_aprovados.setText("✅ APROVADOS: 0")
        self.label_reprovados.setText("❌ REPROVADOS: 0")
        
        self.progress_bar.setMaximum(self.total_simulacao)
        self.progress_bar.setValue(0)
        
        self.label_status.setText(f"🎭 Simulação iniciada: {self.total_simulacao} pares (normal+shape)")
        
        # Iniciar processamento do primeiro par
        self.processar_proximo_par()
    
    def criar_pares_simulacao(self):
        """Cria pares de imagem normal + shape para simulação"""
        pares = []
        
        # Para cada imagem normal, encontrar shape correspondente
        for normal_path in self.current_images:
            normal_name = normal_path.name
            
            # Buscar shape correspondente
            shape_path = None
            for shape_candidate in self.shape_images:
                if self.images_match(normal_name, shape_candidate.name):
                    shape_path = shape_candidate
                    break
            
            if shape_path:
                pares.append({
                    'normal': normal_path,
                    'shape': shape_path,
                    'normal_name': normal_name,
                    'shape_name': shape_path.name
                })
                print(f"📌 Par criado: {normal_name} + {shape_path.name}")
            else:
                print(f"⚠️ Shape não encontrada para: {normal_name}")
        
        print(f"✅ {len(pares)} pares criados para simulação")
        return pares
    
    def images_match(self, normal_name: str, shape_name: str) -> bool:
        """Verifica se imagem normal e shape correspondem baseado no prefixo antes do _&Cam"""
        
        # Método principal: usar prefixo antes do _&Cam (igual ao sistema antigo)
        if '_&Cam' in normal_name and '_&Cam' in shape_name:
            prefixo_normal = normal_name.split('_&Cam')[0]
            prefixo_shape = shape_name.split('_&Cam')[0]
            
            # Verificar se os prefixos são iguais
            if prefixo_normal == prefixo_shape:
                return True
        
        # Método secundário: nome exato (sem extensão)
        normal_base = Path(normal_name).stem
        shape_base = Path(shape_name).stem
        if normal_base == shape_base:
            return True
            
        # Método terciário: timestamp matching para casos específicos
        import re
        normal_id = re.search(r'(\d{6}_\d{6}_\d{10})', normal_name)
        if normal_id:
            normal_timestamp = normal_id.group(1)
            if normal_timestamp in shape_name:
                return True
        
        return False
    
    def processar_proximo_par(self):
        """Processa próximo par na simulação com delay"""
        if self.indice_simulacao >= len(self.pares_simulacao):
            self.finalizar_simulacao()
            return
        
        par_atual = self.pares_simulacao[self.indice_simulacao]
        
        # Exibir par atual na interface
        self.exibir_par_simulacao(par_atual)
        
        # Processar shape (imagem principal para análise)
        self.processar_par_async(par_atual)
        
        print(f"🎭 Processando par {self.indice_simulacao + 1}/{self.total_simulacao}: "
              f"{par_atual['normal_name']} + {par_atual['shape_name']}")
    
    def exibir_par_simulacao(self, par: dict):
        """Exibe par atual na interface (normal + shape)"""
        try:
            # Carregar e exibir imagem normal (apenas visualização)
            normal_img = cv2.imread(str(par['normal']))
            if normal_img is not None:
                display_normal = cv2.resize(normal_img, (640, 480))
                self.display_image_in_label(display_normal, self.label_img_normal)
                self.label_img_normal.setToolTip(f"NORMAL (visualização): {par['normal_name']}")
            
            # Carregar e exibir imagem shape (análise principal)
            shape_img = cv2.imread(str(par['shape']))
            if shape_img is not None:
                display_shape = cv2.resize(shape_img, (640, 480))
                self.display_image_in_label(display_shape, self.label_img_mask)
                self.label_img_mask.setToolTip(f"SHAPE (análise): {par['shape_name']}")
            
        except Exception as e:
            print(f"⚠️ Erro ao exibir par: {e}")
    
    def processar_par_async(self, par: dict):
        """Processa par (shape é a imagem principal) de forma assíncrona"""
        def on_success(result):
            approved, percentage, mask = result
            # Usar sinal thread-safe ao invés de chamada direta
            self.par_processed_signal.emit(approved, percentage, mask, par)
            
        def on_error(error):
            # Usar sinal thread-safe ao invés de chamada direta
            self.par_processed_signal.emit(False, 100.0, np.zeros((100, 100)), par)
            print(f"❌ Erro no processamento do par: {error}")
        
        # Submeter processamento da SHAPE (imagem principal)
        submit_async_task(
            self.processar_shape_principal,
            par,
            priority=WorkerPriority.NORMAL,
            callback=on_success,
            error_callback=on_error
        )
    
    def processar_shape_principal(self, par: dict) -> Tuple[bool, float, np.ndarray]:
        """
        Processa SHAPE como imagem principal comparando com referências APROVADAS (100% perfeitas)
        As imagens da pasta "Imagens Shape Aprovadas" são consideradas padrão ouro (0% defeito)
        """
        start_time = time.time()
        
        try:
            # Carregar SHAPE (imagem principal para análise)
            shape_img = cv2.imread(str(par['shape']))
            if shape_img is None:
                raise ValueError(f"Não foi possível carregar shape: {par['shape']}")
            
            # Carregar NORMAL (contexto/referência visual)
            normal_img = cv2.imread(str(par['normal']))
            
            # GARANTIR QUE ESTAMOS USANDO AS REFERÊNCIAS APROVADAS (100% PERFEITAS)
            referencias_aprovadas = self.garantir_referencias_aprovadas()
            
            if not referencias_aprovadas:
                print("⚠️ Nenhuma referência aprovada disponível!")
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # PROCESSAR SHAPE CONTRA REFERÊNCIAS APROVADAS (PADRÃO OURO)
            # Comparação: Shape atual vs Imagens 100% aprovadas
            result = self.image_processor.detect_defects_optimized(shape_img, referencias_aprovadas)
            
            # Log detalhado do processo
            approved, defect_percentage, mask = result
            print(f"🎯 SIMULAÇÃO: {par['shape_name']}")
            print(f"   📊 Comparado contra {len(referencias_aprovadas)} referências APROVADAS (100%)")
            print(f"   📈 Defeitos encontrados: {defect_percentage:.2f}%")
            print(f"   🎯 Limiar configurado: {self.image_processor.sensitivity:.2f}%")
            print(f"   {'✅ APROVADA' if approved else '❌ REPROVADA'}")
            
            # Registrar performance
            processing_time = time.time() - start_time
            self.performance_monitor.record_processing_time("pair_processing", processing_time)
            
            return result
            
        except Exception as e:
            print(f"❌ Erro no processamento da shape principal: {e}")
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def garantir_referencias_aprovadas(self):
        """
        Garante que estamos usando apenas as imagens da pasta 'Imagens Shape Aprovadas' 
        como referências 100% perfeitas
        """
        # Verificar se temos referências carregadas
        if hasattr(self, 'processed_references') and self.processed_references:
            return self.processed_references
        
        # Carregar especificamente da pasta de aprovadas
        pasta_aprovadas = Path("Imagens Shape Aprovadas")
        
        if not pasta_aprovadas.exists():
            print(f"⚠️ Pasta de referências aprovadas não encontrada: {pasta_aprovadas}")
            return []
        
        try:
            print(f"🔄 Carregando referências aprovadas de: {pasta_aprovadas}")
            referencias_aprovadas = self.image_processor.preprocess_reference_images(str(pasta_aprovadas))
            print(f"✅ {len(referencias_aprovadas)} referências APROVADAS carregadas (padrão 100%)")
            
            # Atualizar referências do sistema
            self.processed_references = referencias_aprovadas
            return referencias_aprovadas
            
        except Exception as e:
            print(f"❌ Erro ao carregar referências aprovadas: {e}")
            return []
    
    def on_par_processed(self, approved: bool, percentage: float, 
                        mask: np.ndarray, par: dict):
        """Callback quando processamento do par termina"""
        # Atualizar tabela com resultado do par
        row_count = self.tabela_resultados.rowCount()
        self.tabela_resultados.insertRow(row_count)
        
        par_name = f"{par['normal_name']} + {par['shape_name']}"
        result_text = "✅ APROVADA" if approved else "❌ REPROVADA"
        
        self.tabela_resultados.setItem(row_count, 0, QTableWidgetItem(par_name))
        self.tabela_resultados.setItem(row_count, 1, QTableWidgetItem(result_text))
        self.tabela_resultados.setItem(row_count, 2, QTableWidgetItem(f"{percentage:.2f}%"))
        
        # Exibir máscara APENAS quando REPROVADA (igual ao sistema antigo)
        if not approved and mask is not None and mask.size > 0:
            try:
                display_mask = cv2.resize(mask, (640, 480))
                # Verificar se estamos na thread principal
                if QApplication.instance().thread() == self.thread():
                    self.display_image_in_label(display_mask, self.label_img_mask)
                    self.label_img_mask.setToolTip(f"MÁSCARA DE DEFEITOS: {result_text} - {percentage:.2f}%")
                else:
                    print("⚠️ on_par_processed chamado fora da thread principal - exibição ignorada")
            except Exception as e:
                print(f"❌ Erro ao exibir máscara: {e}")
        
        # Quando APROVADA, manter a imagem Shape original (não sobrescrever)
        if approved:
            try:
                if QApplication.instance().thread() == self.thread():
                    self.label_img_mask.setToolTip(f"SHAPE APROVADA: {result_text} - {percentage:.2f}%")
            except Exception as e:
                print(f"❌ Erro ao atualizar tooltip: {e}")
        
        # Atualizar progresso
        self.indice_simulacao += 1
        self.progress_bar.setValue(self.indice_simulacao)
        
        # Atualizar contadores de produção
        self.total_mancais += 1
        if approved:
            self.total_aprovados += 1
        else:
            self.total_reprovados += 1
        
        self.label_total_mancais.setText(f"📦 Total de Mancais: {self.total_mancais}")
        self.label_aprovados.setText(f"✅ Aprovados: {self.total_aprovados}")
        self.label_reprovados.setText(f"❌ Reprovados: {self.total_reprovados}")
        
        # Adicionar resultado à tabela de resultados
        try:
            result_text = "✅ APROVADA" if approved else "❌ REPROVADA"
            processing_time = tempo_processamento if 'tempo_processamento' in locals() else 0.0
            difference = (1.0 - similarity) * 100 if 'similarity' in locals() else 0.0
            
            # Usar apenas o nome do arquivo sem o caminho
            filename_only = os.path.basename(shape_path) if 'shape_path' in locals() else "N/A"
            
            self.add_result_to_table(filename_only, result_text, difference, processing_time)
        except Exception as e:
            print(f"Erro ao adicionar à tabela: {e}")
        
        # Status atual - Atualizar texto e cor de fundo dinamicamente
        status_text = "✅ APROVADA" if approved else "❌ REPROVADA"
        bg_color = "#10161A"  # Background fixo
        text_color = "#06FFA5" if approved else "#FF3131"  # Verde neon ou Vermelho neon
        border_color = "#06FFA5" if approved else "#FF3131"
        
        self.label_status.setText(f"{status_text}")
        self.label_status.setStyleSheet(f"""
            color: {text_color}; 
            font-weight: bold; 
            font-size: 22px;
            padding: 15px;
            background-color: {bg_color};
            border-radius: 8px;
            border: 2px solid {border_color};
        """)
        
        # Atualizar indicadores de status coloridos - REMOVIDO (status dinâmico já aplicado acima)
        # self.atualizar_status_visual(approved, percentage)
        
        # Delay antes do próximo par
        QTimer.singleShot(4000, self.processar_proximo_par)
    
    def finalizar_simulacao(self):
        """Finaliza simulação e exibe estatísticas"""
        self.btn_iniciar.setEnabled(True)
        self.btn_iniciar.setText("🚀 Iniciar Simulação Par a Par")
        
        # Calcular estatísticas
        total = self.tabela_resultados.rowCount()
        approved_count = sum(1 for row in range(total) 
                           if "✅" in self.tabela_resultados.item(row, 1).text())
        
        approval_rate = (approved_count / total * 100) if total > 0 else 0
        
        self.label_status.setText(
            f"✅ Simulação concluída: {approved_count}/{total} pares aprovados "
            f"({approval_rate:.1f}% taxa de aprovação)"
        )
        
        # Exibir resultados finais
        QMessageBox.information(self, "Simulação Concluída", 
                               f"🎭 Simulação Par a Par Finalizada!\n\n"
                               f"📊 Resultados:\n"
                               f"• Total de pares: {total}\n"
                               f"• Aprovados: {approved_count}\n" 
                               f"• Reprovados: {total - approved_count}\n"
                               f"• Taxa de aprovação: {approval_rate:.1f}%\n\n"
                               f"🚀 Sistema pronto para modo remoto!")
        
        print(f"🎯 Simulação finalizada: {approved_count}/{total} aprovados ({approval_rate:.1f}%)")
    
    def iniciar_processamento_async(self):
        """Inicia simulação par a par usando Imagens Shape Aprovadas como referência 100%"""
        # Verificar especificamente as pastas obrigatórias
        pasta_normal = Path("imagens/normal")
        pasta_shape = Path("imagens/shape") 
        pasta_aprovadas = Path("Imagens Shape Aprovadas")
        
        missing = []
        if not pasta_normal.exists():
            missing.append("📁 imagens/normal/ (imagens normais para visualização)")
        if not pasta_shape.exists():
            missing.append("📁 imagens/shape/ (imagens shape para análise)")
        if not pasta_aprovadas.exists():
            missing.append("📁 Imagens Shape Aprovadas/ (referências 100% perfeitas)")
            
        if missing:
            QMessageBox.warning(self, "Pastas Obrigatórias - Simulador", 
                               f"🎯 SIMULADOR REQUER TODAS AS PASTAS:\n\n"
                               f"❌ Ausente(s):\n" + "\n".join([f"• {m}" for m in missing]) + 
                               f"\n\n📋 FUNCIONAMENTO:\n"
                               f"• imagens/normal/ → VISUALIZAÇÃO (esquerda)\n"
                               f"• imagens/shape/ → ANÁLISE (direita)\n"
                               f"• Imagens Shape Aprovadas/ → REFERÊNCIA 100%\n\n"
                               f"🔍 LÓGICA: Shape vs Aprovadas = % defeito")
            return
        
        # Verificar se as imagens estão carregadas
        if not self.current_images or not self.shape_images:
            QMessageBox.warning(self, "Carregamento", 
                               "Aguarde o carregamento das imagens normal e shape.")
            return
        
        # Garantir que as referências aprovadas estão carregadas
        if not hasattr(self, 'processed_references') or not self.processed_references:
            print("🔄 Forçando carregamento das referências aprovadas...")
            self.garantir_referencias_aprovadas()
            
        if not self.processed_references:
            QMessageBox.warning(self, "Referências", 
                               "Erro ao carregar referências da pasta 'Imagens Shape Aprovadas'.")
            return
        
        print(f"🎯 SIMULAÇÃO PRONTA:")
        print(f"   📂 Normal: {len(self.current_images)} imagens (visualização)")
        print(f"   📂 Shape: {len(self.shape_images)} imagens (análise)")  
        print(f"   📂 Aprovadas: {len(self.processed_references)} referências (100% padrão)")
        
        # Iniciar simulação par a par
        self.iniciar_simulacao_par_a_par()
    
    def process_single_image_async(self, img_path: str, index: int):
        """Processa uma única imagem de forma assíncrona"""
        def on_success(result):
            approved, percentage, mask = result
            self.processing_finished.emit(approved, percentage, mask, img_path)
            
        def on_error(error):
            self.processing_finished.emit(False, 100.0, np.zeros((100, 100)), img_path)
            print(f"❌ Erro no processamento de {Path(img_path).name}: {error}")
        
        # Submeter tarefa
        submit_async_task(
            self.process_image_task,
            img_path,
            priority=WorkerPriority.NORMAL,
            callback=on_success,
            error_callback=on_error
        )
    
    def process_image_task(self, img_path: str) -> Tuple[bool, float, np.ndarray]:
        """Tarefa de processamento de imagem (executada em thread separada)"""
        start_time = time.time()
        
        # Carregar imagem normal
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Não foi possível carregar: {img_path}")
        
        # REMOVIDO: Auto-aprovação por nomenclatura (SEGURANÇA CRÍTICA)
        # Todas as imagens devem passar por análise real, sem exceções
        
        # Buscar imagem shape correspondente
        shape_img = self.find_corresponding_shape(img_path)
        
        # Detectar defeitos (com ou sem shape)
        if shape_img is not None:
            result = self.image_processor.detect_defects_with_shape(img, shape_img, self.processed_references)
            print(f"🎭 Processamento com shape para: {Path(img_path).name}")
        else:
            result = self.image_processor.detect_defects_optimized(img, self.processed_references)
            print(f"📸 Processamento apenas normal para: {Path(img_path).name}")
        
        # Registrar performance
        processing_time = time.time() - start_time
        self.performance_monitor.record_processing_time("image_processing", processing_time)
        
        return result
    
    def find_corresponding_shape(self, img_path: str) -> Optional[np.ndarray]:
        """Encontra imagem shape correspondente para processamento"""
        try:
            img_name = Path(img_path).name
            base_name = Path(img_name).stem
            
            # Procurar shape correspondente usando mesma lógica da interface
            for shape_path in self.shape_images:
                shape_name = shape_path.name
                shape_base = Path(shape_name).stem
                
                # Estratégias de matching
                if base_name == shape_base:
                    return cv2.imread(str(shape_path))
                
                # Matching por timestamp
                import re
                normal_id = re.search(r'(\d{6}_\d{6}_\d{10})', base_name)
                if normal_id:
                    normal_timestamp = normal_id.group(1)
                    if normal_timestamp in shape_name:
                        return cv2.imread(str(shape_path))
                
                # Matching por sequência
                normal_seq = re.search(r'_(\d{10})_', base_name)
                if normal_seq:
                    normal_number = normal_seq.group(1)
                    if normal_number in shape_name:
                        return cv2.imread(str(shape_path))
            
            return None
            
        except Exception as e:
            print(f"⚠️ Erro ao buscar shape para processamento: {e}")
            return None
    
    def on_processing_finished(self, approved: bool, percentage: float, 
                             mask: np.ndarray, img_path: str):
        """Callback quando processamento de imagem termina"""
        # Atualizar tabela
        row_count = self.tabela_resultados.rowCount()
        self.tabela_resultados.insertRow(row_count)
        
        img_name = Path(img_path).name
        result_text = "✅ APROVADA" if approved else "❌ REPROVADA"
        result_color = "green" if approved else "red"
        
        self.tabela_resultados.setItem(row_count, 0, QTableWidgetItem(img_name))
        
        result_item = QTableWidgetItem(result_text)
        result_item.setForeground(QApplication.instance().palette().color(
            QApplication.instance().palette().ColorRole.WindowText if approved else 
            QApplication.instance().palette().ColorRole.WindowText
        ))
        self.tabela_resultados.setItem(row_count, 1, result_item)
        
        self.tabela_resultados.setItem(row_count, 2, QTableWidgetItem(f"{percentage:.2f}%"))
        
        # Atualizar progresso
        current_progress = self.progress_bar.value() + 1
        self.progress_bar.setValue(current_progress)
        
        # Verificar se terminou
        if current_progress >= self.progress_bar.maximum():
            self.btn_iniciar.setEnabled(True)
            self.btn_iniciar.setText("🚀 Iniciar Processamento Assíncrono")
            
            # Estatísticas finais
            total = self.tabela_resultados.rowCount()
            approved_count = sum(1 for row in range(total) 
                               if "✅" in self.tabela_resultados.item(row, 1).text())
            
            approval_rate = (approved_count / total * 100) if total > 0 else 0
            
            self.label_status.setText(
                f"✅ Processamento concluído: {approved_count}/{total} aprovadas "
                f"({approval_rate:.1f}% taxa de aprovação)"
            )
    
    def on_task_finished(self, worker_id: str, task_id: str):
        """Callback quando task assíncrona termina"""
        print(f"✅ Task {task_id} concluída no worker {worker_id}")
    
    def on_task_error(self, worker_id: str, task_id: str, error: str, trace: str):
        """Callback quando task assíncrona falha"""
        print(f"❌ Erro na task {task_id} (worker {worker_id}): {error}")
    
    def exibir_imagem_atual(self):
        """Exibe imagem atual na interface (normal + shape correspondente)"""
        if not self.current_images or self.current_index >= len(self.current_images):
            return
        
        # Carregar e exibir imagem normal
        img_path = str(self.current_images[self.current_index])
        
        try:
            img = cv2.imread(img_path)
            if img is not None:
                # Redimensionar para exibição
                display_img = cv2.resize(img, (640, 480))
                self.display_image_in_label(display_img, self.label_img_normal)
                
                # Atualizar título
                img_name = Path(img_path).name
                self.label_img_normal.setToolTip(f"Normal {self.current_index + 1}/{len(self.current_images)}: {img_name}")
                
                # Tentar encontrar imagem shape correspondente
                self.exibir_shape_correspondente(img_name)
                
        except Exception as e:
            print(f"⚠️ Erro ao exibir imagem normal: {e}")
    
    def exibir_shape_correspondente(self, img_name: str):
        """Encontra e exibe imagem shape correspondente à imagem normal"""
        try:
            # Extrair identificador base da imagem normal (sem extensão)
            base_name = Path(img_name).stem
            
            # Procurar imagem shape correspondente
            shape_correspondente = None
            
            for shape_path in self.shape_images:
                shape_name = shape_path.name
                shape_base = Path(shape_name).stem
                
                # Estratégias de matching:
                # 1. Nome exato
                if base_name == shape_base:
                    shape_correspondente = shape_path
                    break
                
                # 2. Contém identificador principal (timestamp ou número)
                # Extrair timestamp/ID da imagem normal
                import re
                normal_id = re.search(r'(\d{6}_\d{6}_\d{10})', base_name)
                if normal_id:
                    normal_timestamp = normal_id.group(1)
                    if normal_timestamp in shape_name:
                        shape_correspondente = shape_path
                        break
                
                # 3. Matching por número de sequência
                normal_seq = re.search(r'_(\d{10})_', base_name)
                if normal_seq:
                    normal_number = normal_seq.group(1)
                    if normal_number in shape_name:
                        shape_correspondente = shape_path
                        break
            
            # Exibir imagem shape se encontrada
            if shape_correspondente:
                shape_img = cv2.imread(str(shape_correspondente))
                if shape_img is not None:
                    # Redimensionar para exibição
                    display_shape = cv2.resize(shape_img, (640, 480))
                    self.display_image_in_label(display_shape, self.label_img_mask)
                    
                    # Atualizar tooltip
                    self.label_img_mask.setToolTip(f"Shape: {shape_correspondente.name}")
                    print(f"🎭 Shape encontrada: {shape_correspondente.name}")
                else:
                    self.exibir_placeholder_shape("Erro ao carregar shape")
            else:
                self.exibir_placeholder_shape(f"Shape não encontrada para: {img_name}")
                
        except Exception as e:
            print(f"⚠️ Erro ao buscar shape: {e}")
            self.exibir_placeholder_shape("Erro na busca")
    
    def exibir_placeholder_shape(self, mensagem: str):
        """Exibe placeholder quando shape não está disponível"""
        # Criar imagem placeholder
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder.fill(40)  # Cinza escuro
        
        # Adicionar texto
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_lines = [
            "🎭 SHAPE/MÁSCARA",
            mensagem,
            "Processamento continuará",
            "apenas com imagem normal"
        ]
        
        y_start = 180
        for i, line in enumerate(text_lines):
            y_pos = y_start + (i * 40)
            text_size = cv2.getTextSize(line, font, 0.7, 2)[0]
            x_pos = (640 - text_size[0]) // 2
            
            color = (100, 150, 255) if i == 0 else (200, 200, 200)
            cv2.putText(placeholder, line, (x_pos, y_pos), font, 0.7, color, 2)
        
        self.display_image_in_label(placeholder, self.label_img_mask)
        self.label_img_mask.setToolTip(mensagem)
    
    def display_image_in_label(self, img: np.ndarray, label: QLabel):
        """Exibe imagem NumPy em QLabel - THREAD SAFE"""
        try:
            # Verificar se estamos na thread principal
            if QApplication.instance().thread() != self.thread():
                print("⚠️ display_image_in_label chamado fora da thread principal!")
                return
            
            if img is None or img.size == 0:
                return
                
            if len(img.shape) == 2:  # Grayscale
                img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:  # BGR to RGB
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            
            # Criar QImage de forma thread-safe
            qt_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Verificar se a imagem é válida
            if qt_image.isNull():
                print("⚠️ QImage inválida criada")
                return
                
            pixmap = QPixmap.fromImage(qt_image)
            
            # Verificar se o label ainda existe
            if not label or label.isHidden():
                return
            
            # Redimensionar mantendo aspecto
            scaled_pixmap = pixmap.scaled(
                label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            
            # Atualizar pixmap na thread principal
            label.setPixmap(scaled_pixmap)
            label.update()  # Forçar atualização
            
        except Exception as e:
            print(f"❌ Erro em display_image_in_label: {e}")
            traceback.print_exc()
    
    def display_images_thread_safe(self, img_teste, img_ref, result_data):
        """Método thread-safe para exibir imagens via sinal"""
        try:
            # Executar na thread principal
            if img_teste is not None:
                self.display_image_in_label(img_teste, self.label_imagem_teste)
            
            if img_ref is not None:
                self.display_image_in_label(img_ref, self.label_imagem_referencia)
            
            # Atualizar dados do resultado se fornecidos
            if result_data:
                # Extrair informações dos dados
                if 'status' in result_data:
                    self.label_status.setText(f"Status: {result_data['status']}")
                if 'diferenca' in result_data:
                    self.label_diferenca.setText(f"Diferença: {result_data['diferenca']:.2f}%")
                    
        except Exception as e:
            print(f"❌ Erro em display_images_thread_safe: {e}")
            traceback.print_exc()
    
    # Métodos de navegação removidos - substituídos por indicadores de status coloridos
    
    def atualizar_status_visual(self, approved: bool, percentage: float):
        """Atualiza indicadores visuais de status baseado no resultado da análise"""
        # REMOVIDO - Status visual agora é atualizado dinamicamente em on_par_processed
        # Mantido para compatibilidade, mas não faz nada
        pass
    
    def inicializar_status_visual(self):
        """Inicializa os indicadores de status (ambos ocultos no início)"""
        # REMOVIDO - Status visual agora é atualizado dinamicamente em on_par_processed
        # Mantido para compatibilidade, mas não faz nada
        pass
    
    def atualizar_sensibilidade(self, valor):
        """Atualiza sensibilidade de detecção"""
        print(f"DEBUG: Slider sensibilidade movido para valor: {valor}")  # Debug
        self.image_processor.sensitivity = valor / 100.0
        self.label_sensibilidade.setText(f"SENSIBILIDADE: {valor/100.0:.2f}%")
        
        # Salvar configuração
        set_setting('sensibilidade', self.image_processor.sensitivity)
        
        print(f"🎯 Sensibilidade atualizada para: {valor/100.0:.2f}%")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Estilo moderno
    
    # Inicializar sistema
    janela = SistemaInspecaoOtimizado()
    janela.show()
    
    try:
        sys.exit(app.exec())
    except KeyboardInterrupt:
        print("🛑 Interrupção do usuário")
        shutdown_async_system()
        sys.exit(0)