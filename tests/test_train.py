from src.train import alert_scores,metric_row

def test_metrics_and_alert():
    x=metric_row([100,200],[110,190]); assert x['MAE']==10 and x['RMSE']==10
    c=alert_scores([100,200,160,100],[100,200,100,180])
    assert (c['TP'],c['FP'],c['FN'],c['TN'])==(1,1,1,1)
    assert c['F1']==0.5
