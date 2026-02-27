"""
Alfa ML Model Training Pipeline v15.1
آموزش مدل یادگیری ماشین برای پیش‌بینی معاملات و تبدیل به ONNX
همگام‌سازی کامل با MQL5 Expert Advisor v14.7
"""

import os
import sys
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# ==========================================
# تنظیمات Logging
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ==========================================
# تنظیمات (Configuration)
# ==========================================
@dataclass
class Config:
    """
    تنظیمات مرکزی پروژه
    
    ویژگی‌های CSV از MQL5 (29 ستون عددی):
    0:Signal, 1:Hour, 2:Day, 3:Spread, 4:Volume, 5:RSI, 6:ADX, 7:Sigma, 8:ATR,
    9:Dist_MA1, 10:Dist_MA50, 11:Dist_MA200, 12:Dist_HTF_MA, 13:Dist_BB_Up, 14:Dist_BB_Low,
    15:Dist_Asian_High, 16:Dist_Asian_Low, 17:Dist_Weekly_Open, 18:COT_Bias, 19:WD_State,
    20:WD_Score, 21:Is_Fractal, 22:Bullish_Div, 23:Bearish_Div, 24:Market_Velocity,
    25:Day_of_Week, 26:Spread_Ratio, 27:Prev_Model_Conf, 28:Is_Exploration
    
    پس از پردازش (30 ویژگی برای ONNX):
    Hour حذف شده و Hour_Sin, Hour_Cos اضافه می‌شود
    """
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    csv_filename: str = 'Alfa_ML_Data.csv'
    model_filename: str = 'Alfa_Model_v15.onnx'
    
    # تعداد ویژگی نهایی برای ONNX (29 - Hour + Hour_Sin + Hour_Cos = 30)
    expected_features: int = 30
    
    cv_splits: int = 5
    random_state: int = 42
    
    # تنظیمات Random Forest
    n_estimators: int = 300
    max_depth: int = 8
    min_samples_leaf: int = 25
    
    # مسیرهای MetaTrader
    mt5_dirs: tuple = (
        r"C:\Program Files\MetaTrader 5\MQL5\Files",
        r"C:\Program Files\MetaTrader 5\Tester\Agent-127.0.0.1-3001\MQL5\Files"
    )
    
    @property
    def csv_path(self) -> Path:
        return self.base_dir / self.csv_filename
    
    @property
    def onnx_path(self) -> Path:
        return self.base_dir / self.model_filename


# ==========================================
# کلاس‌های اصلی
# ==========================================
class DataLoader:
    """بارگذاری و پاکسازی داده‌ها"""
    
    # ستون‌هایی که نباید به عنوان ویژگی استفاده شوند (نشت داده یا متادیتا)
    LEAKAGE_COLUMNS = frozenset({
        'Time', 'Is_Win', 'Profit', 'Target', 
        'StrategyTag', 'Ticket', 'Close_Price'
    })
    
    def __init__(self, config: Config):
        self.config = config
        self._df: Optional[pd.DataFrame] = None
    
    def load_and_clean(self) -> pd.DataFrame:
        """بارگذاری و پاکسازی داده‌ها"""
        if not self.config.csv_path.exists():
            raise FileNotFoundError(f"فایل داده یافت نشد: {self.config.csv_path}")
        
        df = pd.read_csv(self.config.csv_path)
        initial_count = len(df)
        
        logger.info(f"ستون‌های CSV: {list(df.columns)}")
        logger.info(f"تعداد رکوردهای اولیه: {initial_count}")
        
        # حذف داده‌های تکراری و ناقص
        df = df.drop_duplicates().dropna()
        final_count = len(df)
        
        removed = initial_count - final_count
        if removed > 0:
            df.to_csv(self.config.csv_path, index=False)
            logger.info(f"دیتابیس پاکسازی شد: {removed} رکورد حذف گردید")
        else:
            logger.info("دیتابیس در حالت ایده‌آل بود")
        
        self._df = df
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        آماده‌سازی ویژگی‌ها و هدف
        
        ترتیب نهایی ویژگی‌ها برای ONNX (30 ویژگی):
        Signal, Day, Spread, Volume, RSI, ADX, Sigma, ATR,
        Dist_MA1, Dist_MA50, Dist_MA200, Dist_HTF_MA, Dist_BB_Up, Dist_BB_Low,
        Dist_Asian_High, Dist_Asian_Low, Dist_Weekly_Open, COT_Bias, WD_State,
        WD_Score, Is_Fractal, Bullish_Div, Bearish_Div, Market_Velocity,
        Day_of_Week, Spread_Ratio, Prev_Model_Conf, Is_Exploration,
        Hour_Sin, Hour_Cos
        """
        # تعیین Target
        target = self._create_target(df)
        
        # حذف ستون‌های نشت داده
        feature_cols = [c for c in df.columns if c not in self.LEAKAGE_COLUMNS]
        X = df[feature_cols].select_dtypes(include=[np.number]).copy()
        
        logger.info(f"ستون‌های ویژگی قبل از encoding: {list(X.columns)}")
        
        # Circular encoding برای Hour
        X = self._encode_hour(X)
        
        features = X.columns.tolist()
        X = X.astype(np.float32)
        y = target.loc[X.index].astype(np.int32)
        
        logger.info(f"تعداد ویژگی‌های نهایی: {len(features)}")
        logger.info(f"ترتیب ویژگی‌ها: {features}")
        
        if len(features) != self.config.expected_features:
            logger.warning(
                f"⚠️ تعداد ویژگی‌ها {len(features)} است (مورد انتظار: {self.config.expected_features})"
            )
        
        return X, y, features
    
    @staticmethod
    def _create_target(df: pd.DataFrame) -> pd.Series:
        """ایجاد ستون Target"""
        if 'Is_Win' in df.columns:
            return (df['Is_Win'] > 0).astype(int)
        elif 'Profit' in df.columns:
            return (df['Profit'] > 0).astype(int)
        # اگر هیچکدام نبود، آخرین ستون را به عنوان target در نظر بگیر
        return (df.iloc[:, -1] > 0).astype(int)
    
    @staticmethod
    def _encode_hour(X: pd.DataFrame) -> pd.DataFrame:
        """
        تبدیل ساعت به ویژگی چرخشی (Circular Encoding)
        
        Hour حذف شده و Hour_Sin, Hour_Cos در انتها اضافه می‌شود
        این دقیقا مطابق با کاری است که MQL5 در f_onnx انجام می‌دهد
        """
        if 'Hour' not in X.columns:
            logger.warning("ستون Hour یافت نشد!")
            return X
        
        hour = X['Hour'].copy()
        X = X.drop(columns=['Hour'])
        
        # اضافه کردن Hour_Sin و Hour_Cos در انتها
        X['Hour_Sin'] = np.sin(2 * np.pi * hour / 24)
        X['Hour_Cos'] = np.cos(2 * np.pi * hour / 24)
        
        return X


class ModelTrainer:
    """آموزش و ارزیابی مدل"""
    
    def __init__(self, config: Config):
        self.config = config
        self.pipeline: Optional[Pipeline] = None
        self.cv_scores: Optional[np.ndarray] = None
    
    def create_pipeline(self) -> Pipeline:
        """ایجاد پایپلاین مدل"""
        clf = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_leaf=self.config.min_samples_leaf,
            max_features='sqrt',
            class_weight='balanced',
            random_state=self.config.random_state,
            n_jobs=-1  # استفاده از همه هسته‌ها
        )
        
        self.pipeline = Pipeline([
            ('scaler', RobustScaler()),
            ('classifier', clf)
        ])
        return self.pipeline
    
    def train_with_cv(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """آموزش با Cross-Validation واقعی"""
        if self.pipeline is None:
            self.create_pipeline()
        
        tscv = TimeSeriesSplit(n_splits=self.config.cv_splits)
        
        logger.info("در حال آموزش با Time Series Cross-Validation...")
        
        # Cross-validation scores
        self.cv_scores = cross_val_score(
            self.pipeline, X, y, 
            cv=tscv, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        # آموزش نهایی روی کل داده
        self.pipeline.fit(X, y)
        
        # ارزیابی
        y_pred = self.pipeline.predict(X)
        train_acc = accuracy_score(y, y_pred)
        
        results = {
            'cv_mean': self.cv_scores.mean(),
            'cv_std': self.cv_scores.std(),
            'train_accuracy': train_acc,
            'confusion_matrix': confusion_matrix(y, y_pred)
        }
        
        self._log_results(results)
        return results
    
    def _log_results(self, results: dict) -> None:
        """نمایش نتایج"""
        logger.info("=" * 60)
        logger.info(f"دقت Cross-Validation: {results['cv_mean']:.2%} (±{results['cv_std']:.2%})")
        logger.info(f"دقت روی داده‌های آموزشی: {results['train_accuracy']:.2%}")
        
        cm = results['confusion_matrix']
        if cm.shape == (2, 2):
            logger.info(f"TN (باخت‌های درست فیلتر شده): {cm[0,0]}")
            logger.info(f"FP (سیگنال‌های اشتباه): {cm[0,1]}")
            logger.info(f"FN (فرصت‌های از دست رفته): {cm[1,0]}")
            logger.info(f"TP (سودهای تایید شده): {cm[1,1]}")
        logger.info("=" * 60)
    
    def get_feature_importance(self, features: List[str], top_n: int = 10) -> pd.Series:
        """دریافت اهمیت ویژگی‌ها"""
        if self.pipeline is None:
            raise ValueError("مدل هنوز آموزش ندیده است")
        
        importances = self.pipeline.named_steps['classifier'].feature_importances_
        return pd.Series(importances, index=features).nlargest(top_n)


class ONNXExporter:
    """تبدیل و صادرات مدل به ONNX"""
    
    def __init__(self, config: Config):
        self.config = config
    
    def export(self, pipeline: Pipeline, n_features: int) -> None:
        """
        تبدیل به ONNX و ذخیره
        
        خروجی مدل با zipmap=False:
        - Output 0: label (int64) با شکل [batch_size]
        - Output 1: probabilities (float) با شکل [batch_size, 2]
          - probabilities[:, 0] = احتمال باخت (class 0)
          - probabilities[:, 1] = احتمال برد (class 1)
        """
        initial_type = [('float_input', FloatTensorType([None, n_features]))]
        
        # مهم: zipmap=False برای خروجی ساده‌تر در MQL5
        options = {id(pipeline): {'zipmap': False}}
        
        onnx_model = convert_sklearn(
            pipeline, 
            initial_types=initial_type, 
            options=options
        )
        
        with open(self.config.onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        
        logger.info(f"✅ مدل ONNX ذخیره شد: {self.config.onnx_path}")
        logger.info(f"   تعداد ویژگی‌های ورودی: {n_features}")
        logger.info(f"   خروجی 0: label با شکل [1]")
        logger.info(f"   خروجی 1: probabilities با شکل [1, 2]")
    
    def copy_to_mt5(self) -> None:
        """کپی به پوشه‌های MetaTrader"""
        for target_dir in self.config.mt5_dirs:
            target_path = Path(target_dir)
            if not target_path.exists():
                logger.info(f"پوشه وجود ندارد (رد شد): {target_dir}")
                continue
            
            try:
                dest = target_path / self.config.model_filename
                shutil.copy2(self.config.onnx_path, dest)
                logger.info(f"✅ مدل به MetaTrader کپی شد: {dest}")
            except PermissionError:
                logger.warning(f"⚠️ عدم دسترسی برای کپی در: {target_dir}")


# ==========================================
# اجرای اصلی
# ==========================================
def main() -> int:
    """تابع اصلی برنامه"""
    logger.info("=" * 60)
    logger.info("شروع پایپلاین آموزش مدل Alfa ML (نسخه 15.1)")
    logger.info("همگام با MQL5 Expert Advisor v14.7")
    logger.info("=" * 60)
    
    try:
        config = Config()
        
        # بارگذاری داده
        loader = DataLoader(config)
        df = loader.load_and_clean()
        X, y, features = loader.prepare_features(df)
        
        logger.info(f"\nتوزیع کلاس‌ها:")
        logger.info(f"  باخت (0): {(y == 0).sum()} ({(y == 0).mean():.1%})")
        logger.info(f"  برد (1): {(y == 1).sum()} ({(y == 1).mean():.1%})")
        
        # آموزش مدل
        trainer = ModelTrainer(config)
        trainer.create_pipeline()
        results = trainer.train_with_cv(X, y)
        
        # نمایش اهمیت ویژگی‌ها
        logger.info("\n۱۰ ویژگی مهم:")
        importance = trainer.get_feature_importance(features, top_n=10)
        for i, (feat, imp) in enumerate(importance.items(), 1):
            logger.info(f"  {i:2d}. {feat:25s}: {imp:.4f}")
        
        # صادرات ONNX
        exporter = ONNXExporter(config)
        exporter.export(trainer.pipeline, len(features))
        exporter.copy_to_mt5()
        
        logger.info("\n✅ پایپلاین با موفقیت تکمیل شد!")
        return 0
        
    except FileNotFoundError as e:
        logger.error(f"❌ فایل یافت نشد: {e}")
        return 1
    except Exception as e:
        logger.exception(f"❌ خطای غیرمنتظره: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    input("\nبرای خروج Enter بزنید...")
    sys.exit(exit_code)
