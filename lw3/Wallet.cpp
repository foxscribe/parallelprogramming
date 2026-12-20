#include "Wallet.h"

Wallet::Wallet(const Money initial)
    : m_money(initial) {
    if (initial < 0)
        throw std::out_of_range("Negative initial wallet balance");
}

Money Wallet::GetBalance() const {
    std::lock_guard lock(m_mutex);
    return m_money;
}

bool Wallet::TryTake(const Money amount) {
    if (amount < 0)
        throw std::out_of_range("Negative amount");

    std::lock_guard lock(m_mutex);

    if (m_money < amount)
        return false;

    m_money -= amount;
    return true;
}

void Wallet::Receive(const Money amount) {
    if (amount < 0)
        throw std::out_of_range("Negative amount");

    std::lock_guard lock(m_mutex);

    if (amount > std::numeric_limits<Money>::max() - m_money)
        throw std::overflow_error("Wallet overflow");

    m_money += amount;
}

bool Wallet::TransferTo(Wallet &destination, const Money amount) {
    if (amount < 0)
        throw std::out_of_range("Negative amount");

    if (this == &destination)
        return true;

    std::scoped_lock lock(m_mutex, destination.m_mutex);

    if (m_money < amount)
        return false;

    if (amount > std::numeric_limits<Money>::max()
        - destination.m_money)
        throw std::overflow_error("Wallet overflow");

    m_money -= amount;
    destination.m_money += amount;

    return true;
}