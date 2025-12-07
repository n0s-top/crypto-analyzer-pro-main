import numpy as np

def kelly_no_stop_recovery(results, rewards=None, risks=None):
    """
    Phiên bản Kelly nâng cao: KHÔNG dừng trade khi vượt MDD mục tiêu.
    Thay vào đó vào 'recovery mode' (vẫn trade, nhưng stake rất nhỏ),
    và tự thoát recovery khi vốn hồi phục.
    """
    # ==== Cấu hình ====
    initial_capital = 100                   # Vốn ban đầu
    min_f_threshold = 0.10                  # Ngưỡng f* tối thiểu cơ bản (giảm để vào nhiều trade hơn)
    max_f_cap = 0.2                         # Giới hạn f* tối đa
    capital_protection_threshold = 0.5      # Nếu vốn < 50% vốn ban đầu thì giảm stake
    base_fraction = 1.0                     # Hệ số cơ sở stake
    volatility_window = 5                   # Số lệnh gần nhất dùng để tính volatility
    target_mdd = 0.20                       # MDD mục tiêu (20%)
    recovery_min_steps = 8                  # Số lượt tối thiểu ở recovery mode trước khi cho phép thoát (an toàn)
    recovery_exit_multiplier = 0.8          # Thoát recovery khi drawdown < target_mdd * recovery_exit_multiplier

    # ==== Trạng thái ====
    equity_list = [initial_capital]
    wins = 0
    losses = 0
    consecutive_losses = 0
    current_capital = initial_capital
    prev_f = 0
    prev_fraction = base_fraction
    recent_results = []
    in_recovery = False
    recovery_counter = 0

    for step, r in enumerate(results, 1):
        reward = rewards[step-1] if rewards else 50
        risk = risks[step-1] if risks else 30
        b = reward / risk

        # Cập nhật win/loss
        if r == 1:
            wins += 1
            consecutive_losses = 0
        else:
            losses += 1
            consecutive_losses += 1

        # Ước lượng p và f* raw (Laplace)
        N = wins + losses
        p = (wins + 1) / (N + 2)
        f_raw = (p * (b + 1) - 1) / b

        # Cập nhật recent results để tính volatility
        recent_results.append(r)
        if len(recent_results) > volatility_window:
            recent_results.pop(0)
        volatility = np.std(recent_results) if recent_results else 0.0
        volatility = min(volatility, 1.0)

        # EMA alpha adaptive: biến động cao -> alpha cao
        ema_alpha = 0.1 + (0.4 * volatility)
        f = ema_alpha * f_raw + (1 - ema_alpha) * prev_f
        prev_f = f
        f = max(min(f, max_f_cap), 0)

        # Adaptive fraction theo drawdown & consecutive losses
        fraction = base_fraction
        if consecutive_losses >= 2:
            fraction *= 0.5
        if current_capital < initial_capital * capital_protection_threshold:
            fraction *= 0.5
        fraction *= max(0.25, 1 - volatility)  # biến động cao → giảm stake (hộp dưới 0.25)

        # Làm mượt fraction bằng EMA
        fraction = ema_alpha * fraction + (1 - ema_alpha) * prev_fraction
        prev_fraction = fraction

        # Giới hạn stake ratio theo drawdown để kiểm soát MDD
        peak = max(equity_list) if equity_list else initial_capital
        drawdown = (peak - current_capital) / peak if peak > 0 else 0.0
        # base max stake ratio (trần) khi không recovery
        base_max_stake_ratio = 0.25
        # Giảm max stake khi drawdown tăng; nhưng tối thiểu 5%
        max_stake_ratio = max(0.05, base_max_stake_ratio * (1 - drawdown / target_mdd))
        max_stake_ratio = min(max_stake_ratio, base_max_stake_ratio)

        # Nếu vượt target_mdd -> vào recovery mode (không dừng trade)
        if drawdown > target_mdd and not in_recovery:
            in_recovery = True
            recovery_counter = 0
            # khi vào recovery giảm mạnh fraction và max_stake_ratio
            fraction *= 0.2           # chỉ đánh 20% của fraction hiện tại
            max_stake_ratio = min(max_stake_ratio, 0.05)  # cap xuống 5%
            reason_enter = f"Vào recovery mode vì Drawdown {drawdown*100:.2f}% > {target_mdd*100:.0f}%"
        else:
            reason_enter = None

        # Nếu đang recovery, áp dụng policy recovery: stake nhỏ, tăng dần theo thời gian nếu hồi phục
        if in_recovery:
            recovery_counter += 1
            # thêm an toàn: giảm fraction theo thời gian trong recovery nếu vẫn thua
            if consecutive_losses >= 1:
                fraction *= 0.5
            # tăng dần fraction (ramp-up) nếu recovery_counter lớn và drawdown giảm
            if recovery_counter >= recovery_min_steps and drawdown < target_mdd * recovery_exit_multiplier:
                # thoát recovery, nhưng ramp up fraction từ một hệ số nhỏ
                in_recovery = False
                # sau khi thoát, đảm bảo fraction không nhảy lớn đột ngột: duy trì 0.5 * base_fraction then EMA sẽ tăng dần
                fraction = max(fraction, 0.5 * base_fraction)
                reason_exit = f"Thoát recovery sau {recovery_counter} lượt vì Drawdown giảm xuống {drawdown*100:.2f}%"
            else:
                reason_exit = None
                # Trong recovery, bóp thêm max_stake_ratio xuống tối thiểu
                max_stake_ratio = min(max_stake_ratio, 0.05)

        # Dynamic min_f_threshold: khi volatility cao → tăng threshold nhẹ
        min_f_threshold_dynamic = min_f_threshold + 0.04 * volatility

        # Tính stake cuối
        stake = f * fraction * current_capital
        skip_reason = None
        # thay đổi chính sách: nếu f quá nhỏ nhưng vẫn muốn trade, thay vì skip hoàn toàn ta cho stake rất nhỏ
        if f < min_f_threshold_dynamic:
            # stake nhỏ dự phòng: 1% vốn hoặc 0.5% nếu đang recovery
            tiny = 0.005 if in_recovery else 0.01
            stake = current_capital * tiny
            skip_reason = f"f* ({f:.4f}) < ngưỡng động ({min_f_threshold_dynamic:.3f}) -> đặt tiny stake {tiny*100:.2f}%"
        # áp cap theo max_stake_ratio
        if stake > current_capital * max_stake_ratio:
            stake = current_capital * max_stake_ratio
            skip_reason = f"Giới hạn stake {max_stake_ratio*100:.1f}% vốn"

        # Áp dụng kết quả trade (nếu stake>0)
        if stake > 0:
            if r == 1:
                current_capital += stake * (reward / risk)
            else:
                current_capital -= stake
        current_capital = max(current_capital, 0.01)
        equity_list.append(current_capital)

        # Cập nhật peak (cho drawdown lần kế tiếp)
        if current_capital > peak:
            peak = current_capital

        # In log chi tiết
        mode = "RECOVERY" if in_recovery else "NORMAL"
        print(f"Lượt N={step}: Mode={mode}, Win={wins}, Lose={losses}, f*={f:.4f}, "
              f"fraction={fraction:.4f}, Stake={stake:.4f}, Capital={current_capital:.4f}, "
              f"Volatility={volatility:.4f}, EMA_alpha={ema_alpha:.4f}, "
              f"Drawdown={drawdown*100:.2f}%, MaxStakeRatio={max_stake_ratio:.2f}")
        if skip_reason:
            print(f"\033[93m-> Ghi chú: {skip_reason}\033[0m")
        if reason_enter:
            print(f"\033[91m⚠️ {reason_enter}\033[0m")
        if 'reason_exit' in locals() and reason_exit:
            print(f"\033[92m✅ {reason_exit}\033[0m")

    # Tính MDD cuối
    peak_eval = equity_list[0]
    mdd = 0.0
    for x in equity_list:
        if x > peak_eval:
            peak_eval = x
        dd = (peak_eval - x) / peak_eval
        if dd > mdd:
            mdd = dd

    print(f"\n✅ Max Drawdown (MDD) = {mdd*100:.2f}%")
    print(f"📈 Final Capital = {current_capital:.2f}")
    return equity_list


# =====================
# Ví dụ test nhanh
# =====================
if __name__ == "__main__":
    # bản test dùng sequence bạn đã dùng trước
    results = [
        1,1,0,0,0,1,1,0,1,0,
        0,0,1,0,1,0,1,1,1,0,
        0,1,1,1,1,0,0,1,0,0,
        1,1,0,0,1,1,0,0,1,1
    ]
    kelly_no_stop_recovery(results)
